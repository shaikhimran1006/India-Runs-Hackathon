"""
TalentSync AI - Behavioral Scoring Engine
Converts redrob_signals into a normalized behavioral score (0-1).
Reflects candidate availability, engagement, and platform trust.
"""

import logging
import math
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

REFERENCE_DATE = datetime(2026, 6, 15)


def compute_availability_multiplier(signals: dict, days_since_active: int) -> float:
    """
    Returns a multiplier in [0.2, 1.0] representing how available and active the candidate is.
    Penalty criteria:
      - Inactive users: days_since_active > 90 -> multiplier * 0.7; days_since_active > 180 -> multiplier * 0.4
      - Slow response: avg_response_time_hours > 72 (3 days) -> multiplier * 0.8; > 168 (7 days) -> multiplier * 0.5
      - Unavailable candidates: notice_period_days > 90 -> multiplier * 0.6; notice_period_days > 120 -> multiplier * 0.4
      - Unrealistic engagement: bot-like behavior (high applications with zero saves/views)
    """
    multiplier = 1.0
    
    # 1. Inactivity
    if days_since_active > 180:
        multiplier *= 0.4
    elif days_since_active > 90:
        multiplier *= 0.7
    elif days_since_active > 60:
        multiplier *= 0.85
        
    # 2. Slow Response
    avg_resp = signals.get("avg_response_time_hours", 24) or 24
    if avg_resp > 168:
        multiplier *= 0.5
    elif avg_resp > 72:
        multiplier *= 0.8
        
    # 3. Unavailable / High Notice Period
    notice_days = signals.get("notice_period_days", 30) or 30
    if notice_days > 120:
        multiplier *= 0.4
    elif notice_days > 90:
        multiplier *= 0.6
    elif notice_days > 60:
        multiplier *= 0.85
        
    # 4. Unrealistic engagement/bot signals or extremely low response
    response_rate = signals.get("recruiter_response_rate", 1.0)
    if response_rate is not None and response_rate < 0.2:
        multiplier *= 0.7  # very unresponsive
        
    apps = signals.get("applications_submitted_30d", 0) or 0
    saves = signals.get("saved_by_recruiters_30d", 0) or 0
    if apps > 30 and saves == 0:
        multiplier *= 0.6  # spam applications, low quality/unrealistic engagement
        
    return float(max(0.2, min(1.0, multiplier)))


def compute_behavioral_score(signals: dict, days_since_active: int) -> float:
    """
    Enhanced behavioral score using all available redrob_signals.
    Returns: float in [0, 1]
    """
    score = 0.0
    
    # 1. Open to work flag (15%)
    open_to_work = 1.0 if signals.get("open_to_work_flag", False) else 0.3
    score += 0.15 * open_to_work
    
    # 2. Activity recency (15%)
    if days_since_active <= 7:
        recency = 1.0
    elif days_since_active <= 30:
        recency = 0.90
    elif days_since_active <= 60:
        recency = 0.70
    elif days_since_active <= 90:
        recency = 0.40
    else:
        recency = 0.10
    score += 0.15 * recency
    
    # 3. Recruiter Response Rate (20%)
    resp_rate = signals.get("recruiter_response_rate", 0.0) or 0.0
    score += 0.20 * resp_rate
    
    # 4. Interview Completion Rate (15%)
    int_rate = signals.get("interview_completion_rate", 0.0) or 0.0
    score += 0.15 * int_rate
    
    # 5. Github Activity Score (10%)
    github_raw = signals.get("github_activity_score", -1)
    if github_raw == -1:
        github = 0.4  # neutral
    else:
        github = min(1.0, github_raw / 100.0)
    score += 0.10 * github
    
    # 6. Recruiter Saves in last 30 days (15%)
    saves = signals.get("saved_by_recruiters_30d", 0) or 0
    saves_score = min(1.0, saves / 15.0)  # capped at 15 saves
    score += 0.15 * saves_score
    
    # 7. Profile Views in last 30 days (Bonus 10%)
    views = signals.get("profile_views_received_30d", 0) or 0
    views_score = min(1.0, views / 50.0)  # capped at 50 views
    score += 0.10 * views_score
    
    # Scale and apply availability multiplier
    multiplier = compute_availability_multiplier(signals, days_since_active)
    final_beh_avail_score = (score / 1.1) * multiplier  # normalize sum of weights
    
    return float(min(1.0, max(0.0, final_beh_avail_score)))


def compute_availability_score(signals: dict) -> float:
    """
    Standalone availability component for the hybrid ranking model.
    """
    return compute_availability_multiplier(signals, 30)


def get_behavioral_flags(signals: dict, days_since_active: int) -> dict:
    """
    Return human-readable flags for explainability.
    """
    flags = {
        "is_active": days_since_active <= 30,
        "open_to_work": signals.get("open_to_work_flag", False),
        "responds_well": (signals.get("recruiter_response_rate", 0) or 0) > 0.5,
        "has_github": (signals.get("github_activity_score", -1) or -1) >= 0,
        "active_github": (signals.get("github_activity_score", -1) or -1) > 30,
        "low_notice": (signals.get("notice_period_days", 180) or 180) <= 30,
        "high_notice": (signals.get("notice_period_days", 0) or 0) > 90,
        "verified": signals.get("verified_email", False) or signals.get("verified_phone", False),
        "days_since_active": days_since_active,
        "notice_days": signals.get("notice_period_days", 90),
        "response_rate": signals.get("recruiter_response_rate", 0),
        "github_score": signals.get("github_activity_score", -1),
        "interview_rate": signals.get("interview_completion_rate", 0),
        "saved_by_recruiters": signals.get("saved_by_recruiters_30d", 0),
    }
    return flags
