# -*- coding: utf-8 -*-
"""
Airside 戲院編更系統 — Google OR-Tools CP-SAT 雲端求解器
直接對接 airside_ui.html，提供數學級全局最優排更 API。
"""

import time
from typing import Any, Dict, List, Optional, Tuple
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from ortools.sat.python import cp_model


app = FastAPI(
    title="Airside Roster CP-SAT Solver",
    version="1.0.0",
    description="Google OR-Tools CP-SAT cloud scheduling engine for MCL AIRSIDE Cinema Roster",
)

# 允許所有來源（支援 file:// 本地雙擊打開 airside_ui.html、Google Sites、Netlify 等）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== 資料模型 ====================

class SolveRequest(BaseModel):
    weekStart: str = ""
    staff: List[Dict[str, Any]]
    dates: List[Dict[str, Any]]
    demands: List[Dict[str, Any]]
    # parsedAvailability[staffId][dayIdx] = { ok, start, end, fullDay, raw, isClosing }
    parsedAvailability: Dict[str, List[Optional[Dict[str, Any]]]] = Field(default_factory=dict)
    existingShifts: Dict[str, List[Optional[Dict[str, Any]]]] = Field(default_factory=dict)
    lockedDays: List[int] = Field(default_factory=list)
    lockedDepts: List[str] = Field(default_factory=list)
    rules: Dict[str, Any] = Field(default_factory=dict)
    logicFlags: Dict[str, bool] = Field(default_factory=dict)
    avoidPairs: List[List[str]] = Field(default_factory=list)
    ftCarryover: Dict[str, float] = Field(default_factory=dict)
    staffPatterns: Dict[str, Any] = Field(default_factory=dict)
    # 上週最後一日（day -1）每位員工收工鐘數，用於跨週 Day 0 防追更
    prevDayEndHours: Dict[str, float] = Field(default_factory=dict)
    timeLimitSec: float = 8.0


# ==================== 時間與輔助工具 ====================

def time_to_hours(t_str: Optional[str]) -> Optional[float]:
    if not t_str or not isinstance(t_str, str):
        return None
    s = t_str.strip()
    if ":" not in s:
        return None
    parts = s.split(":")
    try:
        h = int(parts[0])
        m = int(parts[1])
    except ValueError:
        return None
    val = h + m / 60.0
    # 凌晨 00:00–05:00 視為 24:00–29:00（延續當日營業）
    if val < 5.0:
        val += 24.0
    return round(val * 4) / 4.0


def hours_to_time(h_val: float) -> str:
    total_min = int(round(h_val * 60))
    h = total_min // 60
    m = total_min % 60
    # 與 airside_ui.html hoursToTime(h, true) 保持一致：24:30 顯示為 00:30
    if h == 24 and m == 30:
        h = 0
    elif h >= 25:
        h = h % 24
    return f"{h:02d}:{m:02d}"


def base_post(post: Optional[str]) -> str:
    if not post:
        return ""
    p = str(post).strip().upper()
    if p in ("TB", "TC", "TU"):
        return p[1]
    return p


def is_training_post(post: Optional[str]) -> bool:
    return str(post or "").strip().upper() in ("TB", "TC", "TU")


def is_frontline(st: Dict[str, Any]) -> bool:
    return st.get("dept") in ("Booking", "Concession", "Usher")


def calc_actual_quarters(start_h: float, end_h: float, staff_type: str) -> int:
    """以 15 分鐘（0.25h）為 1 單位計算實際支薪工時（已扣 PT 飯鐘）"""
    raw = max(0.0, end_h - start_h)
    brk = 0.0
    if staff_type == "PT":
        if raw >= 8.0:
            brk = 0.5
        elif raw >= 4.0:
            brk = 0.25
    actual = max(0.0, raw - brk)
    return int(round(actual * 4))


def get_shift_segments(cand: Dict[str, Any]) -> List[Tuple[str, float, float]]:
    """回傳班次嘅 (base_post, start_h, end_h) 列表，用於計算覆蓋同衝突配對"""
    if cand["status"] != "WORK":
        return []
    s = cand["start_h"]
    e = cand["end_h"]
    p1 = base_post(cand.get("post"))
    sw_post = cand.get("swapPost")
    sw_h = cand.get("swap_h")
    if sw_post and sw_h is not None and s < sw_h < e:
        p2 = base_post(sw_post)
        return [(p1, s, sw_h), (p2, sw_h, e)]
    return [(p1, s, e)]


def compute_candidate_coverage(cand: Dict[str, Any], st: Dict[str, Any], close_h: float) -> Dict[str, int]:
    """精準對齊 airside_ui.html 的 computeDailyCoverage 判定邏輯（支援大節日 BM/CM/UM 高峰中更）"""
    cov = {
        "BE": 0, "BM": 0, "BL": 0,
        "CE": 0, "CM": 0, "CL": 0,
        "UE": 0, "UM": 0, "UL": 0,
        "M": 0, "CLOSING": 0,
        "MGRE": 0, "MGRM": 0, "MGRL": 0, "PROJE": 0, "PROJL": 0,
    }
    if cand["status"] != "WORK":
        return cov


    s = cand["start_h"]
    e = cand["end_h"]
    dept = st.get("dept")

    if is_frontline(st) and e >= close_h - 1e-6:
        cov["CLOSING"] = 1

    if cand.get("post") == "MGR" or dept == "Management":
        if s >= 10.0 and e <= 21.0:
            cov["MGRM"] = 1
        else:
            if s < 10.0 or (s < 14.0 and e <= 21.0):
                cov["MGRE"] = 1
            if e > 21.0:
                cov["MGRL"] = 1
        return cov


    if cand.get("post") == "PROJ" or dept == "Projectionist":
        if s < 14.0:
            cov["PROJE"] = 1
        if e >= 22.0:
            cov["PROJL"] = 1
        return cov


    segs = get_shift_segments(cand)
    if len(segs) == 2:
        (p1, s1, e1), (p2, s2, e2) = segs
        for px, sx, ex in ((p1, s1, e1), (p2, s2, e2)):
            if px == "M":
                if 12.0 - 1e-6 <= sx <= 13.5 + 1e-6 and 20.0 - 1e-6 <= ex <= 22.5 + 1e-6:
                    cov["M"] = 1
            elif px in ("B", "C", "U"):
                is_e = (9.0 - 1e-6 <= sx <= 10.0 + 1e-6)
                is_l = (ex >= 22.5 - 1e-6)
                if is_e:
                    cov[px + "E"] = 1
                if is_l:
                    cov[px + "L"] = 1
                if (not is_e) and (not is_l) and (10.5 - 1e-6 <= sx <= 15.0 + 1e-6) and (18.0 - 1e-6 <= ex <= 22.0 + 1e-6):
                    cov[px + "M"] = 1
    else:
        bp = base_post(cand.get("post"))
        if bp == "M":
            # M 中更嚴格定義：返 12:00–13:30 至 20:00–22:30 收工
            if 12.0 - 1e-6 <= s <= 13.5 + 1e-6 and 20.0 - 1e-6 <= e <= 22.5 + 1e-6:
                cov["M"] = 1
        elif bp in ("B", "C", "U"):
            # B/C/U 早更：朝早返 09:00–10:00；夜更：收工 22:30–00:30 (>= 22.5)；高峰中更 (BM/CM/UM)：非早非夜且 10:30–15:00 開、18:00–22:00 收
            covers_early = (9.0 - 1e-6 <= s <= 10.0 + 1e-6)
            covers_late = (e >= 22.5 - 1e-6)
            if covers_early:
                cov[bp + "E"] = 1
            if covers_late and (not covers_early or (e - s >= 10.0)):
                cov[bp + "L"] = 1
            if (not covers_early) and (not covers_late) and (10.5 - 1e-6 <= s <= 15.0 + 1e-6) and (18.0 - 1e-6 <= e <= 22.0 + 1e-6):
                cov[bp + "M"] = 1
    return cov


# 精準對齊 airside_ui.html computePostHandoverIssues：
# 14:00–22:30 每 15 分鐘一格（34 格，中點 mid = t + 0.125），徹底覆蓋 19:30–22:30 晚段疊更／斷更！
HANDOVER_15M_SLICES: List[Tuple[str, float, float]] = [
    (f"H{int(round(t * 4))}", t, t + 0.25)
    for t in [14.0 + 0.25 * i for i in range(34)]
]
TIMELINE_SLOTS: List[Tuple[str, float, float]] = [
    ("AM", 9.5, 14.0),
    *HANDOVER_15M_SLICES,
]


def compute_timeline_coverage(cand: Dict[str, Any], st: Dict[str, Any]) -> Dict[str, int]:
    """15 分鐘精準時間軸覆蓋（與 UI 紅色/黃色 ⚠ 斷更/疊更檢查 100% 同源）"""
    out: Dict[str, int] = {}
    if cand["status"] != "WORK" or not is_frontline(st):
        return out
    segs = get_shift_segments(cand)
    for sname, t_s, t_e in TIMELINE_SLOTS:
        if sname.startswith("H"):
            mid = t_s + 0.125
            for p, s, e in segs:
                if p in ("B", "C", "U") and s <= mid <= e:
                    out[f"{p}_{sname}"] = 1
        else:
            slot_len = t_e - t_s
            for p, s, e in segs:
                if p in ("B", "C", "U") and (min(e, t_e) - max(s, t_s)) >= slot_len * 0.60:
                    out[f"{p}_{sname}"] = 1
    return out


def get_daily_timeline_needs(dem: Dict[str, Any], post_mid_start: float = 12.0, post_mid_end: float = 20.0) -> List[Tuple[str, int, int, str, bool]]:
    """回傳 (tl_key, min_needed, max_allowed, post_code, is_handover_15m)；大節日 BM/CM/UM 於 postMidStart..postMidEnd 豁免防疊更上限"""
    needs: List[Tuple[str, int, int, str, bool]] = []
    d = dem or {}
    for p, ek, mk, lk in (("B", "BE", "BM", "BL"), ("C", "CE", "CM", "CL"), ("U", "UE", "UM", "UL")):
        en = int(d.get(ek, 0) or 0)
        mn = int(d.get(mk, 0) or 0)
        ln = int(d.get(lk, 0) or 0)
        if en <= 0 and mn <= 0 and ln <= 0:
            continue
        min_need = min(en, ln) if (en > 0 and ln > 0) else max(en, ln)
        max_allow = max(en, ln)
        needs.append((f"{p}_AM", en, en + (mn if post_mid_start < 14.0 else 0), p, False))
        for sname, t_s, _ in HANDOVER_15M_SLICES:
            mid_t = t_s + 0.125
            mid_bonus = mn if (mn > 0 and post_mid_start <= mid_t <= post_mid_end) else 0
            # 19:30 之後屬於晚市主場，嚴格以夜更需求 ln 為準；14:00–19:30 交接段以 min(en,ln)..max(en,ln) 為準，並加上合法中更豁免
            if t_s >= 19.5 - 1e-6:
                needs.append((f"{p}_{sname}", ln, ln + mid_bonus, p, True))
            else:
                needs.append((f"{p}_{sname}", min_need, max_allow + mid_bonus, p, True))
    return needs


def segments_conflict_bc(c1: Dict[str, Any], c2: Dict[str, Any]) -> bool:
    """檢查兩個候選班次有冇喺 B 或 C 同崗位出現時間重疊（U 位或不同崗位不算衝突）"""
    if c1["status"] != "WORK" or c2["status"] != "WORK":
        return False
    segs1 = get_shift_segments(c1)
    segs2 = get_shift_segments(c2)
    for p1, s1, e1 in segs1:
        if p1 not in ("B", "C"):
            continue
        for p2, s2, e2 in segs2:
            if p1 == p2 and min(e1, e2) - max(s1, s2) > 0.24:
                return True
    return False


# ==================== 候選班次生成器 ====================

def get_allowed_posts(st: Dict[str, Any], allow_tc: bool) -> List[str]:
    """回傳同事可勝任嘅前線崗位（正職熟手優先，TB/TC/TU 視乎 allow_tc）"""
    skills = [str(sk).strip().upper() for sk in (st.get("skills") or [])]
    posts = []
    for p in ("B", "C", "U"):
        if p in skills:
            posts.append(p)
        elif allow_tc and ("T" + p) in skills:
            posts.append("T" + p)
    # M 補位需要 B/C/U 或明確擁有 M 技能
    has_all_bcu = all(p in skills for p in ("B", "C", "U"))
    if "M" in skills or has_all_bcu:
        posts.append("M")
    return posts


def generate_candidates_for_cell(
    st: Dict[str, Any],
    day_idx: int,
    date_info: Dict[str, Any],
    avail: Optional[Dict[str, Any]],
    existing: Optional[Dict[str, Any]],
    is_locked_cell: bool,
    rules: Dict[str, Any],
    logic: Dict[str, bool],
    staff_pattern: Optional[Dict[str, Any]],
    day_demand: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """為單一 (員工, 日期) 生成精煉但高覆蓋度嘅合法候選班次清單"""
    open_s = time_to_hours(date_info.get("openStart")) or 9.5
    open_e = time_to_hours(date_info.get("openEnd")) or 24.5
    dept = st.get("dept")
    st_type = st.get("type", "PT")

    # 1) 如果已被鎖定（格仔🔒 / 整日 / 整部門），原樣保留唯一候選
    if is_locked_cell:
        if existing and existing.get("status") == "WORK":
            sh_s = time_to_hours(existing.get("start")) or open_s
            sh_e = time_to_hours(existing.get("end")) or open_e
            sw_h = time_to_hours(existing.get("swapTime")) if existing.get("swapTime") else None
            return [{
                "status": "WORK",
                "post": existing.get("post", "U"),
                "start_h": sh_s,
                "end_h": sh_e,
                "swapPost": existing.get("swapPost"),
                "swap_h": sw_h,
                "locked": bool(existing.get("locked")),
                "raw_existing": existing,
                "pref_bonus": 0,
                "is_fixed": True,
            }]
        return [{
            "status": existing.get("status") if existing else "NONE",
            "post": "",
            "start_h": 0.0,
            "end_h": 0.0,
            "locked": bool(existing.get("locked")) if existing else False,
            "raw_existing": existing,
            "pref_bonus": 0,
            "is_fixed": True,
        }]

    # 2) 預設假期（AL / LB / SL / LW）直接保留唔改動
    if existing and existing.get("status") in ("AL", "LB", "SL", "LW"):
        return [{
            "status": existing["status"],
            "post": "",
            "start_h": 0.0,
            "end_h": 0.0,
            "locked": bool(existing.get("locked")),
            "raw_existing": existing,
            "pref_bonus": 0,
            "is_fixed": True,
        }]

    # 3) 經理 / 機房獨立排班（融合歷史早／中／夜傾向）
    if dept == "Management":
        if not logic.get("autoMgr", False):
            # 唔自動排經理：原樣保留現有設定
            return generate_candidates_for_cell(
                st, day_idx, date_info, avail, existing, True, rules, logic, staff_pattern
            )
        use_h = bool(logic.get("useHistAffinity", True))
        tot_m = ((staff_pattern or {}).get("earlyCount", 0) or 0) + ((staff_pattern or {}).get("midCount", 0) or 0) + ((staff_pattern or {}).get("lateCount", 0) or 0)
        b_e = int(round((((staff_pattern or {}).get("earlyCount", 0) or 0) / tot_m) * 90)) if (use_h and tot_m >= 3) else 0
        b_m = int(round((((staff_pattern or {}).get("midCount", 0) or 0) / tot_m) * 90)) if (use_h and tot_m >= 3) else 0
        b_l = int(round((((staff_pattern or {}).get("lateCount", 0) or 0) / tot_m) * 90)) if (use_h and tot_m >= 3) else 0
        cands = [
            {"status": "OFF", "post": "", "start_h": 0.0, "end_h": 0.0, "pref_bonus": 0},
            {"status": "WORK", "post": "MGR", "start_h": 9.0, "end_h": 18.0, "pref_bonus": 20 + b_e},
            {"status": "WORK", "post": "MGR", "start_h": 11.0, "end_h": 20.0, "pref_bonus": 12 + b_m},
            {"status": "WORK", "post": "MGR", "start_h": 15.5, "end_h": open_e, "pref_bonus": 20 + b_l},
        ]
        return cands

    if dept == "Projectionist":
        if not logic.get("autoProj", False):
            return generate_candidates_for_cell(
                st, day_idx, date_info, avail, existing, True, rules, logic, staff_pattern
            )
        use_h = bool(logic.get("useHistAffinity", True))
        tot_p = ((staff_pattern or {}).get("earlyCount", 0) or 0) + ((staff_pattern or {}).get("lateCount", 0) or 0)
        b_e = int(round((((staff_pattern or {}).get("earlyCount", 0) or 0) / tot_p) * 110)) if (use_h and tot_p >= 3) else 0
        b_l = int(round((((staff_pattern or {}).get("lateCount", 0) or 0) / tot_p) * 110)) if (use_h and tot_p >= 3) else 0
        cands = [
            {"status": "OFF", "post": "", "start_h": 0.0, "end_h": 0.0, "pref_bonus": 0},
            {"status": "WORK", "post": "PROJ", "start_h": 8.5, "end_h": 17.5, "pref_bonus": 20 + b_e},
            {"status": "WORK", "post": "PROJ", "start_h": 15.5, "end_h": open_e, "pref_bonus": 20 + b_l},
        ]
        return cands

    # 4) 前線員工（Booking / Concession / Usher）
    cands: List[Dict[str, Any]] = []
    early_e = time_to_hours(rules.get("earlyEnd")) or 16.0
    late_s = time_to_hours(rules.get("lateStart")) or 16.0
    mid_s = time_to_hours(rules.get("midStart")) or 12.0
    mid_e = time_to_hours(rules.get("midEnd")) or 22.5
    allow_tc = bool(logic.get("allowTC", rules.get("allowTC", True)))
    allow_swap = bool(logic.get("allowAutoSwap", rules.get("allowAutoSwap", True)))
    pt_min_4h = bool(logic.get("ptMin4h", True))
    c_open_0915 = bool(logic.get("cOpen0915", True))
    u_late_2230 = bool(logic.get("uLateStay2230", True))
    use_hist = bool(logic.get("useHistAffinity", True))

    # 判定可用時間窗口
    if st_type == "FT":
        # FT 預設全日可用，除非特別有 OFF
        av_ok = True
        av_s = 9.25 if c_open_0915 else open_s
        av_e = open_e
        cands.append({"status": "OFF", "post": "", "start_h": 0.0, "end_h": 0.0, "pref_bonus": 0})
    else:
        av_ok = bool(avail and avail.get("ok"))
        if not av_ok:
            # 冇報更 -> 只能空白（NONE）
            return [{"status": "NONE", "post": "", "start_h": 0.0, "end_h": 0.0, "pref_bonus": 0}]
        av_s = float(avail.get("start", open_s))
        av_e = float(avail.get("end", open_e))
        # PT 有報更但未派工 -> Cut 更 'X'
        cands.append({"status": "X", "post": "", "start_h": 0.0, "end_h": 0.0, "pref_bonus": 0})

    allowed_posts = get_allowed_posts(st, allow_tc)
    if not allowed_posts:
        return cands

    # 從 AI 學習庫取得熟手崗位與早／中／夜／收尾偏好（相容 postCounts 與 posts）
    post_counts = (staff_pattern or {}).get("postCounts") or (staff_pattern or {}).get("posts") or {}
    total_hist = sum(v for v in post_counts.values() if isinstance(v, (int, float))) or 1
    early_hist = (staff_pattern or {}).get("earlyCount", 0) or 0
    mid_hist = (staff_pattern or {}).get("midCount", 0) or 0
    late_hist = (staff_pattern or {}).get("lateCount", 0) or 0
    closing_hist = (staff_pattern or {}).get("closingCount", 0) or 0
    wd_hist = (staff_pattern or {}).get("workDays", 0) or total_hist
    raw_top = (staff_pattern or {}).get("topShifts") or []
    top_shift_list = [
        (item if isinstance(item, str) else item.get("range", ""))
        for item in raw_top
        if isinstance(item, (str, dict))
    ]
    closing_capable = bool(
        st.get("canClose")
        or (avail and avail.get("end", 0) >= open_e - 0.01)
        or st_type == "FT"
    )

    def calc_hist_bonus(post_code: str, s_h: float, e_h: float) -> int:
        if not use_hist:
            return 0
        bp = base_post(post_code)
        bonus = 0
        # 部門原屬崗位微加分
        dept_map = {"Booking": "B", "Concession": "C", "Usher": "U"}
        if dept_map.get(dept) == bp:
            bonus += 15
        if staff_pattern:
            p_ratio = (post_counts.get(bp, 0) or 0) / total_hist
            bonus += int(round(p_ratio * 85))
            shift_tot = early_hist + mid_hist + late_hist
            if shift_tot >= 3:
                if bp == "M":
                    bonus += int(round((mid_hist / shift_tot) * 45))
                elif s_h < 14.0:
                    bonus += int(round((early_hist / shift_tot) * 45))
                elif e_h > 19.0:
                    bonus += int(round((late_hist / shift_tot) * 45))
            if e_h >= open_e - 0.01 and wd_hist >= 3:
                bonus += int(round((closing_hist / max(1, wd_hist)) * 65))
            if top_shift_list:
                rng = f"{hours_to_time(s_h)}-{hours_to_time(e_h)}"
                if rng in top_shift_list[:3]:
                    idx = top_shift_list[:3].index(rng)
                    bonus += (50, 32, 20)[idx]
        return bonus

    seen_keys = set()

    def add_work_cand(post_code: str, s_h: float, e_h: float, swap_post: Optional[str] = None, swap_h: Optional[float] = None, extra_pen: int = 0):
        # 嚴格夾喺報更窗口內
        s_h = round(s_h * 4) / 4.0
        e_h = round(e_h * 4) / 4.0
        if s_h < av_s - 1e-6 or e_h > av_e + 1e-6:
            return
        dur = e_h - s_h
        if dur <= 0.5 or dur > 12.5:
            return
        if st_type == "PT" and pt_min_4h and dur < 4.0:
            return
        if st_type == "FT" and dur < 6.5:
            return
        # Usher 夜更留守至 >= 22:30（除非報更較早結束）
        bp = base_post(swap_post or post_code)
        if u_late_2230 and bp == "U" and s_h >= 14.0 and e_h < 22.5 and av_e >= 22.5:
            return

        key = (post_code, s_h, e_h, swap_post or "", swap_h or 0.0)
        if key in seen_keys:
            return
        seen_keys.add(key)

        bonus = calc_hist_bonus(post_code, s_h, e_h) - extra_pen
        # Training 職員作為後備，扣少許分確保熟手優先
        if is_training_post(post_code) or (swap_post and is_training_post(swap_post)):
            bonus -= 1800
        # 避免 > 11 小時長鐘
        if logic.get("avoidLongShift", True) and dur > 11.0:
            bonus -= 3500 if st_type == "FT" else 2200
        # 跨崗位轉位加少許成本，只有真係幫到補位先觸發
        if swap_post:
            bonus -= 180

        cands.append({
            "status": "WORK",
            "post": post_code,
            "start_h": s_h,
            "end_h": e_h,
            "swapPost": swap_post,
            "swap_h": swap_h,
            "pref_bonus": bonus,
        })

    # --- 為每個合法崗位生成標準早／中／夜／收尾／彈性時段 ---
    for p in allowed_posts:
        bp = base_post(p)
        if bp == "M":
            # M 補位嚴格定義：返 12:00–13:30 至 20:00–22:30 收工
            for ms, me, mpen in (
                (12.0, 22.5, 0),
                (12.0, 21.0, 20),
                (12.0, 20.0, 40),
                (12.5, 21.5, 30),
                (13.0, 22.0, 25),
                (13.0, 22.5, 20),
                (13.5, 22.5, 25),
            ):
                if av_s <= ms + 1e-6 and av_e >= me - 1e-6:
                    add_work_cand("M", ms, me, extra_pen=mpen)
            # 若報更窗口喺 12:00–13:30 開工且 20:00–22:30 收工，亦精準貼合
            s_m = max(12.0, av_s)
            e_m = min(22.5, av_e)
            if 12.0 - 1e-6 <= s_m <= 13.5 + 1e-6 and 20.0 - 1e-6 <= e_m <= 22.5 + 1e-6 and (e_m - s_m) >= 6.5:
                add_work_cand("M", s_m, e_m, extra_pen=60)
            continue

        early_start_std = 9.25 if (bp == "C" and c_open_0915) else open_s
        if st_type == "PT" and av_s > early_start_std and av_s <= 12.0:
            early_start_use = av_s
        else:
            early_start_use = max(early_start_std, av_s)

        # 早更候選（支援 16:00–19:30 每半小時精準無縫交接，例如 09:30-19:30 精準對接 19:30-00:30，零紅黃⚠！）
        early_ends = [early_e, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5] if st_type == "FT" else [early_e, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, min(av_e, 19.5)]
        for ee in early_ends:
            if early_start_use < 14.0 and ee <= av_e:
                add_work_cand(p, early_start_use, ee)

        # 夜更候選（夜更必須收 22:30–00:30，移除 21:30 / 22:00 假夜更）
        late_starts = [15.0, 15.5, late_s, 16.5, 17.0, 17.5, 18.0] if st_type == "FT" else [late_s, 16.5, 17.0, 17.5, 18.0, 18.5, max(late_s, av_s)]
        late_ends = [22.5] if bp in ("B", "C") else [22.5, 23.0]
        for ls in late_starts:
            for le in late_ends:
                if ls >= av_s and le <= av_e and le > 19.0:
                    add_work_cand(p, ls, le)

        # 00:30 收尾夜更（補齊 PT 高頻 16:00 / 16:30 / 17:00 / 17:30 / 18:00 / 18:30 - 00:30）
        if closing_capable and av_e >= open_e - 0.01:
            close_starts = [16.0, 16.5, 17.0, 17.5, 18.0, 18.5] if st_type == "PT" else [15.0, 15.5, 16.0, 16.5, 17.0]
            for cs in close_starts:
                if cs >= av_s:
                    pen = 0 if bp == "U" else (280 if st_type == "FT" else 600)
                    add_work_cand(p, cs, open_e, extra_pen=pen)

        # 全日長更（覆蓋早+夜；為 C 位 09:15 開工提供精準 11.00h 09:15-20:15 避免誤觸 >11h ⚠長鐘！）
        if av_s <= early_start_std + 1.0 and av_e >= 22.5:
            add_work_cand(p, early_start_use, 22.5)
            if st_type == "FT":
                add_work_cand(p, early_start_use, 20.5)
                if early_start_use + 11.0 < 20.5:
                    add_work_cand(p, early_start_use, early_start_use + 11.0)

        # 貼合特殊報更窗口（例如只報 12:00-18:00 或 18:30-22:30）
        if st_type == "PT" and av_e - av_s >= 4.0 and av_e - av_s <= 11.0:
            add_work_cand(p, av_s, av_e)

        # 大時大節高峰中更（BM / CM / UM）：當日需求 > 0 時自動生成 12:00-20:00 及彈性中更候選
        if bp in ("B", "C", "U") and int((day_demand or {}).get(bp + "M", 0) or 0) > 0:
            pm_s = time_to_hours(rules.get("postMidStart")) or 12.0
            pm_e = time_to_hours(rules.get("postMidEnd")) or 20.0
            if pm_e <= pm_s:
                pm_s, pm_e = 12.0, 20.0
            for ms, me, mpen in (
                (pm_s, pm_e, 0),
                (pm_s - 0.5, pm_e, 15),
                (pm_s + 0.5, pm_e + 0.5, 15),
                (pm_s + 1.0, pm_e + 1.0, 25),
                (pm_s, pm_e - 1.0, 30),
                (11.5, 19.5, 25),
                (12.0, 21.0, 20),
            ):
                if 10.5 - 1e-6 <= ms <= 15.0 + 1e-6 and 18.0 - 1e-6 <= me <= 22.0 + 1e-6:
                    if av_s <= ms + 1e-6 and av_e >= me - 1e-6:
                        add_work_cand(p, ms, me, extra_pen=mpen)
            # 11:00–21:30 內彈性中更窗口（4h–9.5h）
            fx_s = max(11.0, av_s)
            fx_e = min(21.5, av_e)
            if (
                10.5 - 1e-6 <= fx_s <= 15.0 + 1e-6
                and 18.0 - 1e-6 <= fx_e <= 22.0 + 1e-6
                and 4.0 <= (fx_e - fx_s) <= 9.5
            ):
                add_work_cand(p, fx_s, fx_e, extra_pen=45)

    # --- 跨崗位半路轉位候選（包含真實高頻 9h 轉位 B/1600U 09:30-18:30、C/1600U 09:15-18:30）---
    bcu_posts = [p for p in allowed_posts if base_post(p) in ("B", "C", "U")]
    if allow_swap and len(bcu_posts) >= 2 and av_s <= 13.0:
        for p1 in bcu_posts:
            bp1 = base_post(p1)
            s1 = max(9.25 if (bp1 == "C" and c_open_0915) else open_s, av_s)
            for p2 in bcu_posts:
                bp2 = base_post(p2)
                if bp1 == bp2:
                    continue
                if bp2 == "U" and bp1 in ("B", "C") and s1 <= 10.0:
                    if av_e >= 18.5:
                        add_work_cand(p1, s1, 18.5, swap_post=p2, swap_h=16.0)
                        add_work_cand(p1, s1, 18.5, swap_post=p2, swap_h=17.0)
                    if st_type == "FT" and av_e >= 19.0:
                        add_work_cand(p1, s1, 19.0, swap_post=p2, swap_h=17.0)
                # 16:00 轉位：早做 p1、夜做 p2（覆蓋 22:30 或 00:30 收尾）
                if av_e >= 22.5 and 22.5 - s1 <= 12.5:
                    add_work_cand(p1, s1, 22.5, swap_post=p2, swap_h=16.0)
                if bp2 == "U" and closing_capable and av_e >= open_e - 0.01 and open_e - max(s1, 12.5) <= 12.5:
                    add_work_cand(p1, max(s1, 12.5), open_e, swap_post=p2, swap_h=16.0)

    return cands


# ==================== 核心 CP-SAT 求解引擎 ====================

def solve_roster_cpsat(req: SolveRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model = cp_model.CpModel()

    staff_list = req.staff
    dates = req.dates
    demands = req.demands
    rules = req.rules or {}
    # 經理與機房一律保留手動更表，不自動編排
    logic = {**(req.logicFlags or {}), "autoMgr": False, "autoProj": False}
    locked_days = set(req.lockedDays or [])
    locked_depts = set(req.lockedDepts or [])

    num_days = min(7, len(dates))
    staff_by_id = {st["id"]: st for st in staff_list}

    # 1) 為每個 (staff, day) 生成候選班次與對應 Boolean 決策變數 x[sid][d][k]
    candidates: Dict[str, List[List[Dict[str, Any]]]] = {}
    x_vars: Dict[str, List[List[cp_model.IntVar]]] = {}
    cand_covs: Dict[str, List[List[Dict[str, int]]]] = {}
    cand_tl_covs: Dict[str, List[List[Dict[str, int]]]] = {}
    cand_qhrs: Dict[str, List[List[int]]] = {}

    for st in staff_list:
        sid = st["id"]
        dept = st.get("dept")
        st_type = st.get("type", "PT")
        existing_arr = (req.existingShifts or {}).get(sid) or [None] * num_days
        avail_arr = (req.parsedAvailability or {}).get(sid) or [None] * num_days
        pat = (req.staffPatterns or {}).get(sid)

        candidates[sid] = []
        x_vars[sid] = []
        cand_covs[sid] = []
        cand_tl_covs[sid] = []
        cand_qhrs[sid] = []

        for d in range(num_days):
            ex = existing_arr[d] if d < len(existing_arr) else None
            av = avail_arr[d] if d < len(avail_arr) else None
            is_locked = (
                d in locked_days
                or dept in locked_depts
                or bool(ex and ex.get("locked"))
            )
            cands = generate_candidates_for_cell(
                st=st,
                day_idx=d,
                date_info=dates[d],
                avail=av,
                existing=ex,
                is_locked_cell=is_locked,
                rules=rules,
                logic=logic,
                staff_pattern=pat,
                day_demand=demands[d] if d < len(demands) else None,
            )
            close_h = time_to_hours(dates[d].get("openEnd")) or 24.5
            vars_d = [model.NewBoolVar(f"x_{sid}_{d}_{k}") for k in range(len(cands))]
            # 每日每位員工必須恰好揀 1 個候選
            model.AddExactlyOne(vars_d)

            covs_d = [compute_candidate_coverage(c, st, close_h) for c in cands]
            tl_d = [compute_timeline_coverage(c, st) for c in cands]
            qhrs_d = [
                calc_actual_quarters(c["start_h"], c["end_h"], st_type) if c["status"] == "WORK" else 0
                for c in cands
            ]

            candidates[sid].append(cands)
            x_vars[sid].append(vars_d)
            cand_covs[sid].append(covs_d)
            cand_tl_covs[sid].append(tl_d)
            cand_qhrs[sid].append(qhrs_d)

    # ==================== 五階段詞典式分層目標（5-Phase Lexicographic CP-SAT） ====================
    # Phase 1（全綠燈優先）：嚴格按 B > C > U > M > 收尾 00:30 清零紅燈短缺 + FT 休假保護 → 鎖死！
    # Phase 2（消滅紅色 ⚠ 斷更）：15 分鐘精準交接網格零斷更（紅色感嘆號 = 0）+ 防追更 + PT 上限 → 鎖死！
    # Phase 3（消滅 ⚠ 長鐘）：優先起用被 Cut 更 (X) 嘅同事頂更，清零 >11h 長更（FT 權重高於 PT）→ 鎖死！
    # Phase 4（消滅黃色 ⚠ 疊更 + 零多餘人手）：15 分鐘零疊更（黃色感嘆號 = 0）+ 零超額人手 → 鎖死！
    # Phase 5（品質微調）：熟手習慣、PT 目標工時、FT 54h 平衡、公平分攤、最少轉位。
    phase1_terms: List[Any] = []
    phase2_red_warn_terms: List[Any] = []
    phase3_long_shift_terms: List[Any] = []
    phase4_yellow_excess_terms: List[Any] = []
    phase5_quality_terms: List[Any] = []

    # 預先標記所有 >11h（前線）或 >10h（經理/機房）長更變數，歸入 Phase 3（嚴格排喺紅⚠之後、黃⚠之前！）
    if logic.get("avoidLongShift", True):
        for st in staff_list:
            sid = st["id"]
            st_type = st.get("type", "PT")
            long_limit = 11.0 if is_frontline(st) else 10.0
            for d in range(num_days):
                for k, c in enumerate(candidates[sid][d]):
                    if c["status"] == "WORK" and not c.get("is_fixed"):
                        if (c["end_h"] - c["start_h"]) > long_limit + 1e-6:
                            # FT 長鐘權重 120、PT 長鐘權重 100（先救 FT 長鐘，再救 PT 長鐘）
                            phase3_long_shift_terms.append(x_vars[sid][d][k] * (120 if st_type == "FT" else 100))

    # 2) 每日人手需求覆蓋（避免多餘人手優先 + 15 分鐘精準無縫接更／防疊更 + 大節日 BM/CM/UM）
    post_mid_start = time_to_hours(rules.get("postMidStart")) or 12.0
    post_mid_end = time_to_hours(rules.get("postMidEnd")) or 20.0
    frontline_keys = ["BE", "BM", "BL", "CE", "CM", "CL", "UE", "UM", "UL", "M", "CLOSING"]
    for d in range(num_days):
        dem = demands[d] if d < len(demands) else {}
        for k in frontline_keys:
            need = int(dem.get(k, 0) or 0)
            supply_terms = []
            for st in staff_list:
                if not is_frontline(st):
                    continue
                sid = st["id"]
                for idx, cov in enumerate(cand_covs[sid][d]):
                    if cov[k] > 0:
                        supply_terms.append(x_vars[sid][d][idx])
            if not supply_terms and need <= 0:
                continue
            excess = model.NewIntVar(0, 20, f"excess_{d}_{k}")
            if supply_terms:
                model.Add(sum(supply_terms) - excess <= need)
            w_ex = 200 if k in ("UE", "UM", "UL") else (150 if k == "CLOSING" else 300)
            phase4_yellow_excess_terms.append(excess * w_ex)
            if need > 0:
                shortage = model.NewIntVar(0, need, f"short_{d}_{k}")
                model.Add(sum(supply_terms) + shortage >= need)
                # 嚴格詞典式層級：B (1000/950) > C (500/480) > U (200/190) > M (100) > 收尾 00:30 (40)
                weight = (
                    1000 if k in ("BE", "BL")
                    else 950 if k == "BM"
                    else 500 if k in ("CE", "CL")
                    else 480 if k == "CM"
                    else 200 if k in ("UE", "UL")
                    else 190 if k == "UM"
                    else 100 if k == "M"
                    else 40
                )
                phase1_terms.append(shortage * weight)

        for tl_key, tl_min, tl_max, p_code, is_ho15 in get_daily_timeline_needs(dem, post_mid_start, post_mid_end):
            tl_terms = [
                x_vars[st["id"]][d][idx]
                for st in staff_list if is_frontline(st)
                for idx, tcov in enumerate(cand_tl_covs[st["id"]][d])
                if tcov.get(tl_key, 0) > 0
            ]
            if not tl_terms and tl_min <= 0:
                continue
            # 紅色感嘆號 ⚠（斷更）：每 15 分鐘活性人數 < min_need → 歸入 Phase 2（嚴格優先過黃色 ⚠！）
            if tl_min > 0:
                tl_sh = model.NewIntVar(0, tl_min, f"tls_{d}_{tl_key}")
                model.Add(sum(tl_terms) + tl_sh >= tl_min)
                if is_ho15:
                    w_gap = 400 if p_code == "B" else (350 if p_code == "C" else 300)
                else:
                    w_gap = 120
                phase2_red_warn_terms.append(tl_sh * w_gap)
            # 黃色感嘆號 ⚠（疊更）：每 15 分鐘活性人數 > max_allow → 歸入 Phase 4
            tl_ex = model.NewIntVar(0, 15, f"tle_{d}_{tl_key}")
            if tl_terms:
                model.Add(sum(tl_terms) - tl_ex <= tl_max)
            w_ov = (80 if p_code == "U" else 120) if is_ho15 else 40
            phase4_yellow_excess_terms.append(tl_ex * w_ov)

        # 經理與機房每日需求（僅在啟用對應開關時強制追求）
        if logic.get("autoMgr", False):
            for mk, mneed in (("MGRE", 1), ("MGRL", 1)):
                terms = [
                    x_vars[st["id"]][d][idx]
                    for st in staff_list if st.get("dept") == "Management"
                    for idx, cov in enumerate(cand_covs[st["id"]][d]) if cov[mk] > 0
                ]
                sh = model.NewIntVar(0, mneed, f"short_{d}_{mk}")
                model.Add(sum(terms) + sh >= mneed)
                phase1_terms.append(sh * 120)

        if logic.get("autoProj", False):
            for pk, pneed in (("PROJE", 1), ("PROJL", 1)):
                terms = [
                    x_vars[st["id"]][d][idx]
                    for st in staff_list if st.get("dept") == "Projectionist"
                    for idx, cov in enumerate(cand_covs[st["id"]][d]) if cov[pk] > 0
                ]
                sh = model.NewIntVar(0, pneed, f"short_{d}_{pk}")
                model.Add(sum(terms) + sh >= pneed)
                phase1_terms.append(sh * 120)

    # 3) 防追更（Clopening：前一日收工至翌日開工相隔 < 11 小時，歸入 Phase 2 硬質素層）
    if logic.get("antiClopen", rules.get("antiClopen", True)):
        for st in staff_list:
            sid = st["id"]
            # 3a) 跨週 Day 0 防追更
            prev_end = (req.prevDayEndHours or {}).get(sid)
            if prev_end is not None:
                for k2, c2 in enumerate(candidates[sid][0]):
                    if c2["status"] == "WORK" and not c2.get("is_fixed"):
                        gap = (24.0 - prev_end) + c2["start_h"]
                        if gap < 11.0 - 1e-6:
                            phase2_red_warn_terms.append(x_vars[sid][0][k2] * 80)

            # 3b) 週內連續兩日防追更
            for d in range(num_days - 1):
                late_idx = [
                    (k1, c1["end_h"])
                    for k1, c1 in enumerate(candidates[sid][d])
                    if c1["status"] == "WORK" and c1["end_h"] >= 20.0
                ]
                early_idx = [
                    (k2, c2["start_h"])
                    for k2, c2 in enumerate(candidates[sid][d + 1])
                    if c2["status"] == "WORK" and c2["start_h"] <= 13.0
                ]
                if not late_idx or not early_idx:
                    continue
                by_end: Dict[float, List[int]] = {}
                for k1, eh in late_idx:
                    by_end.setdefault(eh, []).append(k1)
                for eh, k1_list in by_end.items():
                    bad_k2 = [k2 for k2, sh in early_idx if (24.0 - eh) + sh < 11.0 - 1e-6]
                    if not bad_k2:
                        continue
                    v_late = model.NewBoolVar(f"cl_l_{sid}_{d}_{int(eh*4)}")
                    v_early = model.NewBoolVar(f"cl_e_{sid}_{d}_{int(eh*4)}")
                    model.Add(sum(x_vars[sid][d][k1] for k1 in k1_list) == v_late)
                    model.Add(sum(x_vars[sid][d + 1][k2] for k2 in bad_k2) == v_early)
                    clopen_viol = model.NewBoolVar(f"cl_v_{sid}_{d}_{int(eh*4)}")
                    model.Add(v_late + v_early - 1 <= clopen_viol)
                    phase2_red_warn_terms.append(clopen_viol * 80)

    # 4) 避免指定配對同事同做同一 B / C 崗位（Phase 3 軟偏好層）
    if logic.get("avoidConflictPairs", True) and req.avoidPairs:
        for p_idx, pair in enumerate(req.avoidPairs):
            if not isinstance(pair, list) or len(pair) < 2:
                continue
            sid_a, sid_b = pair[0], pair[1]
            if sid_a not in x_vars or sid_b not in x_vars:
                continue
            for d in range(num_days):
                for post_chk in ("B", "C"):
                    for slot_name, t_start, t_end in (("E", 9.0, 16.0), ("L", 16.0, 24.5)):
                        ka_list = [
                            k for k, c in enumerate(candidates[sid_a][d])
                            if any(p == post_chk and min(e, t_end) - max(s, t_start) > 0.24 for p, s, e in get_shift_segments(c))
                        ]
                        kb_list = [
                            k for k, c in enumerate(candidates[sid_b][d])
                            if any(p == post_chk and min(e, t_end) - max(s, t_start) > 0.24 for p, s, e in get_shift_segments(c))
                        ]
                        if not ka_list or not kb_list:
                            continue
                        va = model.NewBoolVar(f"cpA_{p_idx}_{d}_{post_chk}_{slot_name}")
                        vb = model.NewBoolVar(f"cpB_{p_idx}_{d}_{post_chk}_{slot_name}")
                        model.Add(sum(x_vars[sid_a][d][k] for k in ka_list) == va)
                        model.Add(sum(x_vars[sid_b][d][k] for k in kb_list) == vb)
                        viol = model.NewBoolVar(f"cpV_{p_idx}_{d}_{post_chk}_{slot_name}")
                        model.Add(va + vb - 1 <= viol)
                        phase5_quality_terms.append(viol * 9000)

    # 5) FT 例假保證（Phase 1）& FT 工時平衡（Phase 3）
    ft_off_min = int(rules.get("ftOffDays", 1) or 1)
    for st in staff_list:
        sid = st["id"]
        if st.get("type") != "FT":
            continue
        dept = st.get("dept")
        if dept == "Management" and not logic.get("autoMgr", False):
            continue
        if dept == "Projectionist" and not logic.get("autoProj", False):
            continue

        leave_vars = []
        work_vars = []
        total_q_terms = []
        for d in range(num_days):
            for k, c in enumerate(candidates[sid][d]):
                if c["status"] in ("OFF", "AL", "LB", "SL", "LW"):
                    leave_vars.append(x_vars[sid][d][k])
                elif c["status"] == "WORK":
                    work_vars.append(x_vars[sid][d][k])
                    total_q_terms.append(x_vars[sid][d][k] * cand_qhrs[sid][d][k])

        min_off = 2 if dept == "Management" else ft_off_min
        if dept in ("Management", "Projectionist") and not logic.get("mgrProjRestDay", True):
            min_off = 0
        if min_off > 0:
            off_short = model.NewIntVar(0, min_off, f"ft_off_sh_{sid}")
            model.Add(sum(leave_vars) + off_short >= min_off)
            phase1_terms.append(off_short * 80)

        # 前線 FT 目標工時平衡：實際返工日數 * 9h - carryover
        if is_frontline(st) and logic.get("ftBalance54", True):
            carry_q = int(round(float((req.ftCarryover or {}).get(sid, 0) or 0) * 4))
            actual_q = model.NewIntVar(0, 7 * 52, f"ft_q_{sid}")
            model.Add(actual_q == sum(total_q_terms))
            work_days_var = model.NewIntVar(0, 7, f"ft_wd_{sid}")
            model.Add(work_days_var == sum(work_vars))
            diff_pos = model.NewIntVar(0, 200, f"ft_dp_{sid}")
            diff_neg = model.NewIntVar(0, 200, f"ft_dn_{sid}")
            model.Add(actual_q - (work_days_var * 36 - carry_q) == diff_pos - diff_neg)
            over_tol = model.NewIntVar(0, 200, f"ft_ot_{sid}")
            model.Add(over_tol >= diff_pos - 8)
            model.Add(over_tol >= diff_neg - 8)
            phase5_quality_terms.append((diff_pos + diff_neg) * 200 + over_tol * 2500)

    # 6) PT 每週上限（Phase 2）、總目標工時對齊、公平分攤工時與 Cut 更（Phase 3）
    pt_max_q = int(round(float(rules.get("ptMaxHours", 44) or 44) * 4))
    pt_target_q = int(round(float(rules.get("ptTargetHours", 460) or 460) * 4))
    pt_total_q_vars = []
    pt_cut_vars = []

    for st in staff_list:
        sid = st["id"]
        if st.get("type") != "PT" or not is_frontline(st):
            continue
        q_terms = []
        cut_terms = []
        avail_days_cnt = 0
        for d in range(num_days):
            for k, c in enumerate(candidates[sid][d]):
                if c["status"] == "WORK":
                    q_terms.append(x_vars[sid][d][k] * cand_qhrs[sid][d][k])
                elif c["status"] == "X":
                    cut_terms.append(x_vars[sid][d][k])
                    avail_days_cnt += 1

        st_q = model.NewIntVar(0, 7 * 52, f"pt_q_{sid}")
        model.Add(st_q == sum(q_terms))
        pt_total_q_vars.append(st_q)

        over_max = model.NewIntVar(0, 200, f"pt_omax_{sid}")
        model.Add(st_q - over_max <= pt_max_q)
        phase2_red_warn_terms.append(over_max * 60)

        if avail_days_cnt > 0 and logic.get("ptFairHours", True):
            st_cut = model.NewIntVar(0, 7, f"pt_cut_{sid}")
            model.Add(st_cut == sum(cut_terms))
            pt_cut_vars.append(st_cut)

    if pt_total_q_vars and pt_target_q > 0:
        sum_pt_q = model.NewIntVar(0, 4000 * 4, "sum_pt_q")
        model.Add(sum_pt_q == sum(pt_total_q_vars))
        pt_over = model.NewIntVar(0, 4000 * 4, "pt_target_over")
        pt_under = model.NewIntVar(0, 4000 * 4, "pt_target_under")
        model.Add(sum_pt_q - pt_target_q == pt_over - pt_under)
        phase5_quality_terms.append(pt_over * 480 + pt_under * 10)

    if logic.get("ptFairHours", True) and pt_total_q_vars:
        max_pt_q = model.NewIntVar(0, 7 * 52, "max_pt_q")
        model.AddMaxEquality(max_pt_q, pt_total_q_vars)
        phase5_quality_terms.append(max_pt_q * 40)
    if logic.get("ptFairHours", True) and pt_cut_vars:
        max_pt_cut = model.NewIntVar(0, 7, "max_pt_cut")
        model.AddMaxEquality(max_pt_cut, pt_cut_vars)
        phase5_quality_terms.append(max_pt_cut * 300)

    # 7) 候選班次自身嘅偏好加分 / 扣分（Phase 5：AI 學習庫熟手度、Training、轉位）
    for st in staff_list:
        sid = st["id"]
        for d in range(num_days):
            for k, c in enumerate(candidates[sid][d]):
                pb = int(c.get("pref_bonus", 0) or 0)
                if pb != 0:
                    phase5_quality_terms.append(x_vars[sid][d][k] * (-pb))

    # 8) 啟動四階段詞典式 CP-SAT 求解（每階段鎖死最優結果再帶 Hint 進入下一階段；支援高達 300 秒深度求解，證明最優即提早結束）
    total_budget = max(4.0, min(300.0, float(req.timeLimitSec or 30.0)))
    phase_log: List[Dict[str, Any]] = []

    def _run_phase(phase_name: str, terms: List[Any], budget_sec: float, prev_solver: Optional[cp_model.CpSolver] = None):
        if prev_solver is not None:
            model.ClearHints()
            for st_h in staff_list:
                sid_h = st_h["id"]
                for d_h in range(num_days):
                    for var_h in x_vars[sid_h][d_h]:
                        model.AddHint(var_h, prev_solver.Value(var_h))
        expr = sum(terms) if terms else 0
        model.Minimize(expr)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = max(1.0, budget_sec)
        s.parameters.num_search_workers = 8
        pt0 = time.perf_counter()
        code = s.Solve(model)
        pelapsed = round(time.perf_counter() - pt0, 2)
        obj_v = int(round(s.ObjectiveValue())) if code in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
        phase_log.append({
            "phase": phase_name,
            "status": s.StatusName(code),
            "objective": obj_v,
            "elapsedSec": pelapsed,
        })
        return s, code, obj_v

    # Phase 1：清零紅燈（短缺）
    s1, code1, obj1 = _run_phase("Phase 1 · 全綠燈清零紅燈", phase1_terms, total_budget * 0.22, None)
    if code1 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "ok": False,
            "status": s1.StatusName(code1),
            "elapsedSec": elapsed,
            "message": f"CP-SAT Phase 1 未能於時限內搵到可行解（狀態：{s1.StatusName(code1)}）",
            "phases": phase_log,
        }
    if phase1_terms and obj1 is not None:
        model.Add(sum(phase1_terms) <= obj1)

    # Phase 2：清零所有紅色感嘆號 ⚠（15 分鐘精細斷更 = 0，嚴格優先！）
    s2, code2, obj2 = _run_phase("Phase 2 · 清零紅色⚠斷更", phase2_red_warn_terms, total_budget * 0.24, s1)
    if code2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if phase2_red_warn_terms and obj2 is not None:
            model.Add(sum(phase2_red_warn_terms) <= obj2)
        cur_solver, cur_code = s2, code2
    else:
        cur_solver, cur_code = s1, code1

    # Phase 3：清零 ⚠ 長鐘（>11h 長更，優先起用被 Cut 更 X 同事頂更，嚴格排喺紅⚠之後、黃⚠之前！）
    s3, code3, obj3 = _run_phase("Phase 3 · 清零⚠長鐘（優先用被Cut更人手）", phase3_long_shift_terms, total_budget * 0.20, cur_solver)
    if code3 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if phase3_long_shift_terms and obj3 is not None:
            model.Add(sum(phase3_long_shift_terms) <= obj3)
        cur_solver, cur_code = s3, code3

    # Phase 4：清零所有黃色感嘆號 ⚠（15 分鐘精細疊更 = 0）＋ 零多餘人手
    s4, code4, obj4 = _run_phase("Phase 4 · 清零黃色⚠疊更與多餘人手", phase4_yellow_excess_terms, total_budget * 0.18, cur_solver)
    if code4 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if phase4_yellow_excess_terms and obj4 is not None:
            model.Add(sum(phase4_yellow_excess_terms) <= obj4)
        cur_solver, cur_code = s4, code4

    # Phase 5：品質微調（熟手習慣、PT 預算、FT 平衡、最少轉位；設上限 20 秒 + 2% 容差，避免雲端 0.1 CPU 空等 200 秒）
    rem_budget = max(1.5, min(20.0, total_budget - (time.perf_counter() - t0)))
    s5, code5, obj5 = _run_phase("Phase 5 · 熟手習慣與工時微調", phase5_quality_terms, rem_budget, cur_solver)
    if code5 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        solver, status_code = s5, code5
    else:
        solver, status_code = cur_solver, cur_code

    elapsed = round(time.perf_counter() - t0, 2)
    status_name = solver.StatusName(status_code)

    # 9) 組裝回傳嘅 shifts（100% 符合 airside_ui.html state.shifts 格式）
    out_shifts: Dict[str, List[Optional[Dict[str, Any]]]] = {}
    swap_count = 0
    total_pt_hours = 0.0
    locked_preserved = 0

    for st in staff_list:
        sid = st["id"]
        st_type = st.get("type", "PT")
        row: List[Optional[Dict[str, Any]]] = []
        for d in range(num_days):
            chosen_idx = 0
            for k, var in enumerate(x_vars[sid][d]):
                if solver.Value(var) == 1:
                    chosen_idx = k
                    break
            c = candidates[sid][d][chosen_idx]
            if c.get("is_fixed"):
                raw_ex = c.get("raw_existing")
                if raw_ex and raw_ex.get("locked"):
                    locked_preserved += 1
                row.append(raw_ex)
                if raw_ex and raw_ex.get("status") == "WORK" and st_type == "PT" and is_frontline(st):
                    total_pt_hours += cand_qhrs[sid][d][chosen_idx] / 4.0
            elif c["status"] == "WORK":
                sh_obj: Dict[str, Any] = {
                    "status": "WORK",
                    "start": hours_to_time(c["start_h"]),
                    "end": hours_to_time(c["end_h"]),
                    "post": c["post"],
                    "locked": False,
                }
                if c.get("swapPost") and c.get("swap_h") is not None:
                    sh_obj["swapPost"] = c["swapPost"]
                    sh_obj["swapTime"] = hours_to_time(c["swap_h"])
                    swap_count += 1
                row.append(sh_obj)
                if st_type == "PT" and is_frontline(st):
                    total_pt_hours += cand_qhrs[sid][d][chosen_idx] / 4.0
            elif c["status"] in ("OFF", "X", "AL", "LB", "SL", "LW"):
                row.append({"status": c["status"], "locked": False})
            else:
                row.append(None)
        out_shifts[sid] = row

    # 10) 計算總人手達標率、紅黃燈統計 + 「紅燈瓶頸診斷器」（Infeasibility Explainer）
    met = 0
    total_need = 0
    red_slots = 0
    excess_slots = 0
    gap_slots = 0
    long_shifts = 0
    yellow_warns = 0
    diagnostics: List[Dict[str, Any]] = []

    for st in staff_list:
        sid = st["id"]
        long_lim = 11.0 if is_frontline(st) else 10.0
        for d in range(num_days):
            for k, var in enumerate(x_vars[sid][d]):
                if solver.Value(var) == 1:
                    c = candidates[sid][d][k]
                    if c["status"] == "WORK" and (c["end_h"] - c["start_h"]) > long_lim + 1e-6:
                        long_shifts += 1
                    break

    fk_labels = {
        "BE": "B 早更", "BM": "B 中更", "BL": "B 夜更",
        "CE": "C 早更", "CM": "C 中更", "CL": "C 夜更",
        "UE": "U 早更", "UM": "U 中更", "UL": "U 夜更",
        "M": "M 補位", "CLOSING": "收尾 00:30",
    }

    for d in range(num_days):
        dem = demands[d] if d < len(demands) else {}
        day_label = (dates[d].get("label") or dates[d].get("date") or f"Day {d+1}") if d < len(dates) else f"Day {d+1}"
        day_cov = {k: 0 for k in frontline_keys}
        day_tl_cov: Dict[str, int] = {}
        day_chosen: Dict[str, Dict[str, Any]] = {}

        for st in staff_list:
            if not is_frontline(st):
                continue
            sid = st["id"]
            for k, var in enumerate(x_vars[sid][d]):
                if solver.Value(var) == 1:
                    day_chosen[sid] = candidates[sid][d][k]
                    for fk in frontline_keys:
                        day_cov[fk] += cand_covs[sid][d][k][fk]
                    for tk, tv in cand_tl_covs[sid][d][k].items():
                        day_tl_cov[tk] = day_tl_cov.get(tk, 0) + tv
                    break

        for fk in ["BE", "BM", "BL", "CE", "CM", "CL", "UE", "UM", "UL", "M", "CLOSING"]:
            need = int(dem.get(fk, 0) or 0)
            got = day_cov[fk]
            if fk != "CLOSING":
                total_need += need
                met += min(got, need)
            if got < need:
                red_slots += (need - got)
                # 瓶頸診斷：點解呢個位綠唔到？
                capable_pool = []
                for st in staff_list:
                    if not is_frontline(st):
                        continue
                    sid = st["id"]
                    can_do_fk = any(cov[fk] > 0 for cov in cand_covs[sid][d])
                    if can_do_fk:
                        ch_c = day_chosen.get(sid, {})
                        st_desc = (
                            f"{ch_c.get('post', ch_c.get('status'))}"
                            if ch_c.get("status") == "WORK"
                            else str(ch_c.get("status", "NONE"))
                        )
                        capable_pool.append(f"{st.get('name', sid)}({st.get('type')}:現排{st_desc})")
                if len(capable_pool) < need:
                    reason = f"硬件唔夠人：當日只有 {len(capable_pool)} 位可做 {fk_labels[fk]}（需求 {need} 人），需補報更或放寬技能。"
                else:
                    reason = f"高優崗位／休假鎖住：當日有 {len(capable_pool)} 位可做 {fk_labels[fk]}，但已優先頂咗更高優崗位（B/C/U）或例假鎖定。"
                diagnostics.append({
                    "dayIdx": d,
                    "dayLabel": day_label,
                    "severity": "RED",
                    "slot": fk,
                    "slotLabel": fk_labels[fk],
                    "got": got,
                    "need": need,
                    "reason": reason,
                    "capableStaff": capable_pool[:8],
                })
            elif got > need:
                excess_slots += (got - need)

        # 統計當日 15 分鐘紅色 ⚠（斷更）與黃色 ⚠（疊更），合併成易讀時段顯示（含 BM/CM/UM 中更豁免）
        for p_code in ("B", "C", "U"):
            en = int(dem.get(p_code + "E", 0) or 0)
            mn = int(dem.get(p_code + "M", 0) or 0)
            ln = int(dem.get(p_code + "L", 0) or 0)
            if en <= 0 and mn <= 0 and ln <= 0:
                continue
            min_n = min(en, ln) if (en > 0 and ln > 0) else max(en, ln)
            max_a = max(en, ln)
            gap_ts = []
            ov_ts = []
            for sname, t_s, t_e in HANDOVER_15M_SLICES:
                got_t = day_tl_cov.get(f"{p_code}_{sname}", 0)
                mid_t = t_s + 0.125
                need_t = ln if t_s >= 19.5 - 1e-6 else min_n
                allow_t = (ln if t_s >= 19.5 - 1e-6 else max_a) + (mn if (mn > 0 and post_mid_start <= mid_t <= post_mid_end) else 0)
                if got_t < need_t:
                    gap_ts.append((t_s, t_e))
                elif got_t > allow_t:
                    ov_ts.append((t_s, t_e))
            if gap_ts:
                gap_slots += 1
                rng_txt = f"{hours_to_time(gap_ts[0][0])}-{hours_to_time(gap_ts[-1][1])}"
                diagnostics.append({
                    "dayIdx": d,
                    "dayLabel": day_label,
                    "severity": "GAP",
                    "slot": f"{p_code}_GAP",
                    "slotLabel": f"{p_code} 位紅色⚠斷更（{rng_txt}）",
                    "got": min(day_tl_cov.get(f"{p_code}_{sn}", 0) for sn, _, _ in HANDOVER_15M_SLICES if (ts := None) or True),
                    "need": min_n,
                    "reason": f"接更斷檔：當日 {p_code} 位喺 {rng_txt} 期間人手不足 {min_n} 人，已嘗試所有報更組合仍無法銜接。",
                    "capableStaff": [],
                })
            elif ov_ts and len(ov_ts) > 2:
                # 超過 30 分鐘（>2 個 15 分鐘格）先計黃色 ⚠ 疊更，與 UI computePostHandoverIssues 30 分鐘寬容一致
                yellow_warns += 1

    pct = round((met / total_need) * 100) if total_need > 0 else 100
    all_green = (red_slots == 0 and excess_slots == 0 and gap_slots == 0 and long_shifts == 0 and yellow_warns == 0)

    return {
        "ok": True,
        "status": status_name,
        "engine": "CP-SAT 5-Phase Lexicographic",
        "elapsedSec": elapsed,
        "shifts": out_shifts,
        "phases": phase_log,
        "diagnostics": diagnostics,
        "stats": {
            "coveragePct": pct,
            "metSlots": met,
            "totalSlots": total_need,
            "redSlots": red_slots,
            "excessSlots": excess_slots,
            "gapSlots": gap_slots,
            "longShifts": long_shifts,
            "yellowWarns": yellow_warns,
            "allGreen": all_green,
            "ptTotalHours": round(total_pt_hours, 2),
            "ptTargetHours": float(rules.get("ptTargetHours", 460) or 460),
            "swapCount": swap_count,
            "lockedPreserved": locked_preserved,
            "objectiveValue": solver.ObjectiveValue(),
        },
    }


# ==================== API 路由 ====================

@app.get("/")
@app.get("/health")
def health_check():
    return {
        "ok": True,
        "service": "Airside Roster CP-SAT Solver",
        "engine": "Google OR-Tools CP-SAT",
    }


# 內置每日防刷保護（預設每日最多 200 次求解，確保永遠留喺免費額度內、防意外爆流量扣錢）
_DAILY_SOLVE_COUNTER: Dict[str, int] = {}
MAX_DAILY_SOLVES = 200


@app.post("/solve")
def solve_endpoint(req: SolveRequest):
    day_key = time.strftime("%Y-%m-%d")
    cnt = _DAILY_SOLVE_COUNTER.get(day_key, 0)
    if cnt >= MAX_DAILY_SOLVES:
        return {
            "ok": False,
            "status": "RATE_LIMITED",
            "elapsedSec": 0.0,
            "message": f"已達今日安全上限（{MAX_DAILY_SOLVES} 次），為防止雲端產生費用已自動暫停，聽日自動重置。",
        }
    _DAILY_SOLVE_COUNTER[day_key] = cnt + 1
    return solve_roster_cpsat(req)
