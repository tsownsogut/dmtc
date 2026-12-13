"""
=====================================================================================
 LOOM  ·  Trợ lý tài chính cá nhân kết nối đa ngân hàng  (DEMO v1.0)
=====================================================================================
 Cài đặt thư viện (requirements):

     pip install "streamlit>=1.40" pandas numpy scikit-learn plotly

 Chạy ứng dụng:

     streamlit run main.py

 Kiến trúc (1 file, Mock Data lưu trong st.session_state, KHÔNG database, KHÔNG JWT thật):

     [1] Cấu hình & dữ liệu danh mục        [6] Cashflow Optimization (Reserve động)
     [2] Custom CSS (Dark / Glassmorphism)  [7] State & hàm tiện ích
     [3] MockOpenBankingAPI (OAuth 2.0)     [8] UI: eKYC · Sidebar · HITL · 4 Tab
     [4] AI Engine (TF-IDF + LogReg + Rule) [9] main()
     [5] Forecast (Weighted + Damped Trend)

 Mã OTP demo: 123456
=====================================================================================
"""
from __future__ import annotations

import copy
import html
import inspect
import math
import random
import re
import time
import unicodedata
import uuid
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Loom · Demo",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ss = st.session_state  # alias cho gọn


# =====================================================================================
# [1] CẤU HÌNH & DỮ LIỆU DANH MỤC
# =====================================================================================
AI_THRESHOLD = 0.85          # dưới ngưỡng này -> kích hoạt Human-in-the-loop
RESERVE_BUFFER = 2_000_000   # buffer cố định cộng vào Reserve động
AFFILIATE_RATE = 0.005       # 0.5% phí giới thiệu của nền tảng
OTP_DEMO = "123456"
INCOME = "Thu nhập"

# Ngân hàng giả lập: số dư ban đầu + lãi suất (%/năm)
BANKS: dict[str, dict] = {
    "vcb":  {"name": "Vietcombank", "short": "VCB",  "c1": "#16a34a", "c2": "#065f46", "balance": 52_300_000, "checking": 0.1, "savings": 4.8},
    "tcb":  {"name": "Techcombank", "short": "TCB",  "c1": "#ef4444", "c2": "#991b1b", "balance": 12_450_000, "checking": 0.1, "savings": 5.2},
    "mb":   {"name": "MB Bank",     "short": "MB",   "c1": "#3b82f6", "c2": "#1e3a8a", "balance": 8_900_000,  "checking": 0.1, "savings": 5.8},
    "bidv": {"name": "BIDV",        "short": "BIDV", "c1": "#06b6d4", "c2": "#155e75", "balance": 6_200_000,  "checking": 0.1, "savings": 4.5},
    "acb":  {"name": "ACB",         "short": "ACB",  "c1": "#8b5cf6", "c2": "#4c1d95", "balance": 3_100_000,  "checking": 0.1, "savings": 5.5},
}
BANK_ORDER = ["vcb", "tcb", "mb", "bidv", "acb"]

# Danh mục: (icon, màu)
CAT_META: dict[str, tuple[str, str]] = {
    "Ăn uống":           ("🍜", "#f59e0b"),
    "Di chuyển":         ("🚗", "#3b82f6"),
    "Mua sắm":           ("🛍️", "#a855f7"),
    "Hoá đơn & Nhà cửa": ("🏠", "#10b981"),
    "Giải trí":          ("🎬", "#ec4899"),
    "Sức khỏe":          ("💊", "#06b6d4"),
    "Giáo dục":          ("📚", "#84cc16"),
    "Thu nhập":          ("💰", "#22c55e"),
    "Tiết kiệm":         ("📈", "#22d3ee"),
    "Khác":              ("❓", "#64748b"),
}
SPEND_CATS = ["Ăn uống", "Di chuyển", "Mua sắm", "Hoá đơn & Nhà cửa", "Giải trí", "Sức khỏe", "Giáo dục"]
SPEND_WEIGHTS = [0.36, 0.20, 0.14, 0.10, 0.09, 0.06, 0.05]
AMOUNT_RANGES = {
    "Ăn uống": (25_000, 220_000), "Di chuyển": (20_000, 300_000), "Mua sắm": (120_000, 1_500_000),
    "Hoá đơn & Nhà cửa": (150_000, 2_500_000), "Giải trí": (60_000, 400_000),
    "Sức khỏe": (80_000, 1_200_000), "Giáo dục": (200_000, 1_800_000),
}

# Tập huấn luyện cho mô hình ML (tên merchant / nội dung chuyển khoản thực tế, không dấu)
TRAIN_SAMPLES: dict[str, list[str]] = {
    "Ăn uống": [
        "tra tien com trua", "CAFE HIGHLANDS NTMK", "SHOPEEFOOD DH2310", "STARBUCKS VINCOM", "tiem banh mi 12",
        "nha hang hai san bien dong", "KFC LOTTE MART", "tra sua KOI THE", "pizza 4P HAI BA TRUNG",
        "bun cha huong lien", "PHO 24 LE LOI", "GRABFOOD DH 2291", "buffet sen tai nam", "LAU BO MANWA",
        "the coffee house 08", "PHUC LONG COFFEE", "com tam sai gon", "BAEMIN DH 8821", "sushi hokkaido",
        "an sang pho gia truyen",
    ],
    "Di chuyển": [
        "GRAB* A2B1234", "GRABBIKE A2B 88", "BE CAR 0923", "taxi VINASUN 1234", "XANG PETROLIMEX",
        "xang PVOIL 123", "ve xe PHUONG NAM", "VE MAY BAY VIETJET", "gojek G-1234", "gui xe toa nha MIPEC",
        "MAI LINH 0234", "XANH SM 0123", "VEXERE 0234", "grab car ve nha", "BAMBOO AIRWAYS VE",
    ],
    "Mua sắm": [
        "SHOPEEPAY DON HANG 2310", "SHOPEE 2409 DH12938", "LAZADA VN 0923", "TIKI DH 0912", "WINMART THANG LONG",
        "BACH HOA XANH NTMK", "COOPMART 0123", "thegioididong DH0987", "UNIQLO VINCOM", "ZARA LE LOI",
        "BIG C AN PHU", "DIEN MAY XANH", "mua quan ao cong so", "mua giay the thao", "AEON MALL HA DONG",
    ],
    "Hoá đơn & Nhà cửa": [
        "CK TIEN NHA T10", "TIEN DIEN EVN HANOI T10", "TIEN NUOC SAWACO", "FPT INTERNET T10",
        "VIETTEL FTTH T10", "phi quan ly chung cu", "sua chua dieu hoa", "mua gas petro", "VNPT FIBER",
        "thanh toan tien rac", "tien wifi thang 11",
    ],
    "Giải trí": [
        "NETFLIX.COM", "SPOTIFY PREMIUM", "CGV CINEMA VINCOM", "GALAXY CINEMA NTMK", "STEAM GAMES",
        "YOUTUBE PREMIUM", "VIEON VIP", "karaoke TAN COC", "FPT PLAY VIP", "LOTTE CINEMA Q7", "bowling time city",
    ],
    "Sức khỏe": [
        "NHA THUOC LONG CHAU", "nha thuoc AN KHANG", "PHARMACITY 0123", "BENH VIEN VIET DUC",
        "kham benh da khoa", "CALIFORNIA FITNESS", "nha khoa PARIS", "BENH VIEN FV", "phong kham tai mui hong",
    ],
    "Giáo dục": [
        "HOC PHI IELTS 11/2024", "TRUNG TAM TIENG ANH", "FAHASA NTMK", "sach ngoai van", "UDEMY COURSE",
        "coursera subscription", "IELTS FIGHTER", "hoc phi dai hoc ky 2", "mua sach on thi toeic",
    ],
    "Thu nhập": [
        "LUONG THANG 10 CTY ABC", "salary OCTOBER", "LAI TIET KIEM QUY", "hoan tien shopee", "bonus Q3",
        "nhan tien chuyen khoan", "REFUND GRAB", "thuong du an", "CO TUC VNM",
    ],
}

# Từ điển Rule-based (tiếng Việt không dấu) - fallback khi ML không chắc chắn
RULES: dict[str, list[str]] = {
    "Ăn uống": ["com", "cafe", "ca phe", "coffee", "pho", "bun cha", "bun bo", "banh mi", "tra sua", "nha hang",
                "quan an", "food", "grabfood", "shopeefood", "baemin", "pizza", "sushi", "buffet", "lau", "an sang",
                "an trua", "an toi", "highlands", "starbucks", "kfc", "phuc long", "com tam", "koi the", "hai san"],
    "Di chuyển": ["grab", "grabbike", "grabcar", "be car", "be bike", "taxi", "vinasun", "mai linh", "xanh sm",
                  "gojek", "xang", "petrolimex", "pvoil", "ve xe", "ve may bay", "vietjet", "bamboo", "vexere",
                  "gui xe", "cuoc xe", "xe om"],
    "Mua sắm": ["shopee", "shopeepay", "lazada", "tiki", "winmart", "vinmart", "bach hoa xanh", "coopmart", "big c",
                "aeon", "thegioididong", "dien may xanh", "uniqlo", "zara", "mua quan ao", "mua giay", "sieu thi"],
    "Hoá đơn & Nhà cửa": ["tien nha", "tien dien", "evn", "tien nuoc", "sawaco", "internet", "viettel", "ftth", "vnpt",
                          "phi quan ly", "chung cu", "sua chua", "gas", "thue nha", "tien rac", "wifi"],
    "Giải trí": ["netflix", "spotify", "cgv", "galaxy cinema", "lotte cinema", "cinema", "youtube premium", "steam",
                 "vieon", "fpt play", "karaoke", "bowling", "game", "phim"],
    "Sức khỏe": ["nha thuoc", "long chau", "an khang", "pharmacity", "benh vien", "kham benh", "phong kham",
                 "nha khoa", "fitness", "gym", "thuoc"],
    "Giáo dục": ["hoc phi", "khoa hoc", "udemy", "coursera", "fahasa", "ielts", "toeic", "trung tam", "sach",
                 "nha sach", "truong"],
    "Thu nhập": ["luong", "salary", "thuong", "bonus", "refund", "hoan tien", "co tuc", "lai tiet kiem", "nhan tien"],
}

# Mô tả "mập mờ" -> dùng để demo Human-in-the-loop
AMBIGUOUS_POOL = [
    "THANH TOAN QR 8821", "POS 0231 HN", "CK NGUYEN VAN BINH", "MUA HANG TAI QUAY 12",
    "GD TT 99231", "QR PAY 0098", "TT HOA DON 5523", "chuyen tien 1234",
]
CREDIT_POOL = ["LUONG THANG 11 CTY ABC", "hoan tien shopee", "thuong du an", "REFUND GRAB", "LAI TIET KIEM QUY"]

STATUS_TEXT = {200: "200 OK", 201: "201 Created", 302: "302 Found", 401: "401 Unauthorized"}


# =====================================================================================
# [2] CUSTOM CSS  —  Dark mode · Glassmorphism · Gradient borders
# =====================================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@500;600;700;800&display=swap');

:root{
  --muted:#94a3b8; --stroke:rgba(148,163,184,.16);
  --indigo:#6366f1; --cyan:#22d3ee; --green:#34d399; --amber:#facc15; --rose:#fb7185;
}
html, body, .stApp{ font-family:'Inter',system-ui,-apple-system,sans-serif; }
.stApp{
  color:#e5e7eb;
  background:
    radial-gradient(900px 520px at 6% -6%, rgba(99,102,241,.30), transparent 60%),
    radial-gradient(820px 520px at 100% 0%, rgba(34,211,238,.16), transparent 55%),
    radial-gradient(760px 620px at 50% 115%, rgba(168,85,247,.18), transparent 60%),
    #060913 !important;
  background-attachment: fixed;
}
[data-testid="stHeader"]{ background:transparent !important; }
#MainMenu, footer, .stAppDeployButton, [data-testid="stDecoration"]{ display:none !important; visibility:hidden; }
.block-container{ padding-top:1.6rem !important; padding-bottom:3rem !important; max-width:1320px; }

h1,h2,h3,h4,h5,h6{ font-family:'Outfit','Inter',sans-serif !important; color:#f8fafc !important; letter-spacing:-.01em; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li{ color:#e2e8f0; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *{ color:#94a3b8 !important; }
label, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p{ color:#cbd5e1 !important; font-weight:500; }
.grad{ background:linear-gradient(90deg,#818cf8,#22d3ee); -webkit-background-clip:text; background-clip:text; color:transparent; }
.dim{ color:#94a3b8; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg, rgba(11,16,32,.96), rgba(6,9,19,.98)) !important;
  border-right:1px solid rgba(148,163,184,.12);
}
section[data-testid="stSidebar"] .block-container{ padding-top:1rem !important; }
.brand{ display:flex; gap:12px; align-items:center; margin:4px 0 14px; }
.brand-logo{ width:42px; height:42px; border-radius:14px; display:grid; place-items:center; font-size:21px;
  background:linear-gradient(135deg,#6366f1,#22d3ee); box-shadow:0 8px 26px rgba(99,102,241,.5); }
.brand-name{ font-family:'Outfit'; font-weight:800; font-size:18px; color:#fff; line-height:1.1; }
.brand-tag{ font-size:11px; color:#94a3b8; letter-spacing:.04em; }
.side-title{ font-size:11px; letter-spacing:.12em; text-transform:uppercase; color:#64748b; font-weight:700; margin:16px 0 8px; }
.profile{ display:flex; gap:12px; align-items:center; padding:12px; border-radius:16px; margin-bottom:6px;
  background:linear-gradient(rgba(15,23,42,.7),rgba(15,23,42,.7)) padding-box,
             linear-gradient(135deg,rgba(52,211,153,.6),rgba(34,211,238,.25)) border-box; border:1px solid transparent; }
.avatar{ width:48px; height:48px; border-radius:50%; display:grid; place-items:center; font-family:'Outfit'; font-weight:800;
  font-size:17px; color:#fff; flex:none; box-shadow:0 6px 20px rgba(0,0,0,.4), 0 0 0 3px rgba(255,255,255,.08); }
.p-name{ font-weight:700; font-size:13.5px; color:#fff; }
.p-meta{ font-size:11px; color:#94a3b8; margin-top:1px; }
.p-badge{ display:inline-block; margin-top:5px; font-size:10.5px; font-weight:700; color:#34d399;
  background:rgba(52,211,153,.12); border:1px solid rgba(52,211,153,.35); padding:1px 8px; border-radius:999px; }
.locked{ padding:12px 14px; border-radius:14px; font-size:12px; color:#fde68a; line-height:1.5;
  background:rgba(250,204,21,.08); border:1px solid rgba(250,204,21,.35); }
.brow{ display:flex; align-items:center; gap:10px; padding:6px 0; }
.bchip{ min-width:40px; height:32px; padding:0 7px; border-radius:10px; display:grid; place-items:center; font-weight:800;
  font-size:10.5px; color:#fff; flex:none; box-shadow:0 4px 14px rgba(0,0,0,.35); letter-spacing:.02em; }
.bname{ font-size:12.5px; font-weight:600; color:#f1f5f9; }
.bstat{ font-size:10.5px; color:#94a3b8; }
.bstat.on{ color:#34d399; }
.live{ margin-left:auto; font-size:10px; font-weight:700; color:#34d399; letter-spacing:.06em; }

/* ---------- Hero / header ---------- */
.topbar{ display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap; margin-bottom:18px; }
.page-title{ font-family:'Outfit'; font-weight:800; font-size:30px; color:#fff; line-height:1.1; }
.page-sub{ font-size:13px; color:#94a3b8; margin-top:4px; }
.chips{ display:flex; gap:8px; flex-wrap:wrap; }
.chip{ font-size:11.5px; font-weight:600; padding:5px 11px; border-radius:999px; color:#cbd5e1;
  background:rgba(148,163,184,.10); border:1px solid rgba(148,163,184,.22); }
.chip.ok{ color:#34d399; background:rgba(52,211,153,.10); border-color:rgba(52,211,153,.35); }
.chip.ind{ color:#a5b4fc; background:rgba(99,102,241,.14); border-color:rgba(129,140,248,.4); }
.hero{ padding:10px 6px 0 0; }
.hero-eyebrow{ font-size:12px; letter-spacing:.2em; color:#22d3ee; font-weight:700; }
.hero-title{ font-family:'Outfit'; font-weight:800; font-size:clamp(38px,4.6vw,60px); line-height:1.02; color:#fff; margin:14px 0 16px; }
.hero-sub{ font-size:15.5px; line-height:1.65; color:#a5b4cc; max-width:560px; }
.feat{ display:flex; gap:12px; align-items:flex-start; margin:14px 0; font-size:14px; color:#dbe4f3; }
.feat i{ font-style:normal; width:36px; height:36px; border-radius:11px; display:grid; place-items:center; flex:none; font-size:17px;
  background:rgba(99,102,241,.16); border:1px solid rgba(129,140,248,.35); }
.feat b{ color:#fff; }

/* ---------- Glass cards ---------- */
.glass, [class*="st-key-glass"]{
  background:linear-gradient(rgba(15,23,42,.62),rgba(15,23,42,.62)) padding-box,
             linear-gradient(135deg,rgba(129,140,248,.55),rgba(34,211,238,.18) 45%,rgba(148,163,184,.10)) border-box;
  border:1px solid transparent; border-radius:20px;
  -webkit-backdrop-filter:blur(16px) saturate(140%); backdrop-filter:blur(16px) saturate(140%);
  box-shadow:0 12px 40px rgba(2,6,23,.55), inset 0 1px 0 rgba(255,255,255,.05);
}
.glass{ padding:18px 20px; }
[class*="st-key-glass"]{ padding:20px 22px !important; }
.card-title{ font-family:'Outfit'; font-weight:700; font-size:16px; color:#f8fafc; margin-bottom:6px; }
.card-sub{ font-size:12px; color:#94a3b8; margin-bottom:6px; }

.mcard{ position:relative; overflow:hidden; border-radius:20px; padding:18px 20px; min-height:136px;
  background:linear-gradient(rgba(15,23,42,.66),rgba(15,23,42,.66)) padding-box,
             linear-gradient(135deg,var(--ac),rgba(148,163,184,.12) 60%) border-box; border:1px solid transparent;
  -webkit-backdrop-filter:blur(16px); backdrop-filter:blur(16px); box-shadow:0 12px 36px rgba(2,6,23,.5); }
.mcard::after{ content:""; position:absolute; right:-46px; top:-46px; width:150px; height:150px; border-radius:50%;
  background:radial-gradient(circle,var(--ac),transparent 70%); opacity:.35; pointer-events:none; }
.mcard-label{ font-size:11.5px; text-transform:uppercase; letter-spacing:.09em; color:#94a3b8; font-weight:700; }
.mcard-value{ font-family:'Outfit'; font-size:clamp(22px,2.2vw,31px); font-weight:700; color:#fff; margin-top:10px; line-height:1.1; }
.mcard-sub{ font-size:12.5px; color:#94a3b8; margin-top:9px; display:flex; gap:6px; align-items:center; flex-wrap:wrap; }
.ac-indigo{ --ac:rgba(129,140,248,.85); } .ac-cyan{ --ac:rgba(34,211,238,.8); }
.ac-green{ --ac:rgba(52,211,153,.8); }   .ac-amber{ --ac:rgba(250,204,21,.8); } .ac-violet{ --ac:rgba(192,132,252,.85); }
.pill{ display:inline-flex; align-items:center; gap:4px; padding:2px 9px; border-radius:999px; font-size:11.5px; font-weight:700; }
.pill.up{ background:rgba(251,113,133,.14); color:#fb7185; } .pill.down{ background:rgba(52,211,153,.14); color:#34d399; }
.pill.flat{ background:rgba(148,163,184,.14); color:#cbd5e1; }

.bankcard{ position:relative; overflow:hidden; border-radius:20px; padding:16px 18px; height:100%;
  background:linear-gradient(rgba(15,23,42,.68),rgba(15,23,42,.68)) padding-box,
             linear-gradient(135deg,var(--b1),rgba(148,163,184,.12) 70%) border-box; border:1px solid transparent;
  box-shadow:0 12px 36px rgba(2,6,23,.5); }
.bankcard::after{ content:""; position:absolute; right:-40px; bottom:-60px; width:160px; height:160px; border-radius:50%;
  background:radial-gradient(circle,var(--b1),transparent 70%); opacity:.28; pointer-events:none; }
.bc-top{ display:flex; align-items:center; gap:10px; }
.bc-name{ font-weight:700; font-size:13.5px; color:#fff; } .bc-acc{ font-size:11px; color:#94a3b8; font-family:ui-monospace,Consolas,monospace; }
.bc-bal{ font-family:'Outfit'; font-weight:700; font-size:22px; color:#fff; margin:14px 0 8px; }
.bc-meta{ display:flex; gap:12px; flex-wrap:wrap; font-size:11px; color:#94a3b8; }
.bc-tok{ margin-top:10px; font-size:10.5px; color:#34d399; }

/* ---------- Transactions ---------- */
.txlist{ display:flex; flex-direction:column; gap:7px; max-height:560px; overflow-y:auto; padding-right:4px; }
.tx{ display:flex; align-items:center; gap:12px; padding:10px 13px; border-radius:15px; transition:all .2s ease;
  background:rgba(255,255,255,.028); border:1px solid rgba(148,163,184,.09); }
.tx:hover{ background:rgba(99,102,241,.09); border-color:rgba(129,140,248,.35); transform:translateX(2px); }
.tx.warn{ background:rgba(250,204,21,.08); border-color:rgba(250,204,21,.5); }
.tx-ic{ width:40px; height:40px; border-radius:13px; display:grid; place-items:center; font-size:19px; flex:none; background:rgba(255,255,255,.05); }
.tx-main{ flex:1; min-width:0; }
.tx-desc{ font-size:13.5px; font-weight:600; color:#f1f5f9; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.tx-meta{ display:flex; gap:8px; align-items:center; margin-top:4px; flex-wrap:wrap; font-size:11.5px; color:#94a3b8; }
.tx-amt{ font-family:'Outfit'; font-weight:700; font-size:15px; white-space:nowrap; }
.tx-amt.neg{ color:#f1f5f9; } .tx-amt.pos{ color:#34d399; } .tx-amt.xfer{ color:#22d3ee; }
.bmini{ font-size:9.5px; font-weight:800; color:#fff; padding:1px 6px; border-radius:6px; }
.cbadge{ font-size:10.5px; font-weight:700; padding:1px 8px; border-radius:999px; }
.cbadge.ok{ color:#34d399; background:rgba(52,211,153,.12); } .cbadge.low{ color:#fde047; background:rgba(250,204,21,.16); }
.cbadge.human{ color:#93c5fd; background:rgba(96,165,250,.16); }
.cbar{ height:3px; background:rgba(148,163,184,.15); border-radius:3px; margin-top:7px; overflow:hidden; }
.cbar > i{ display:block; height:100%; border-radius:3px; }

/* ---------- HITL warning box ---------- */
[class*="st-key-warnbox"]{
  background:linear-gradient(135deg,rgba(250,204,21,.24),rgba(245,158,11,.10)) !important;
  border:1.5px solid #facc15 !important; border-radius:18px !important; padding:16px 20px 14px !important; margin-bottom:10px;
  box-shadow:0 0 0 0 rgba(250,204,21,.55), 0 10px 40px rgba(250,204,21,.22); animation:pulseWarn 1.9s infinite;
}
@keyframes pulseWarn{
  0%{ box-shadow:0 0 0 0 rgba(250,204,21,.55), 0 10px 40px rgba(250,204,21,.20); }
  70%{ box-shadow:0 0 0 16px rgba(250,204,21,0), 0 10px 40px rgba(250,204,21,.20); }
  100%{ box-shadow:0 0 0 0 rgba(250,204,21,0), 0 10px 40px rgba(250,204,21,.20); }
}
.warn-title{ font-weight:800; font-size:15px; color:#fde047; display:flex; gap:8px; align-items:center; }
.warn-desc{ font-size:13px; color:#fef3c7; margin-top:8px; line-height:1.55; }
.warn-desc b{ color:#fff; }

/* ---------- Misc blocks ---------- */
.formula{ font-family:ui-monospace,Consolas,monospace; font-size:12.5px; color:#c7d2fe; padding:10px 14px; border-radius:12px;
  background:rgba(99,102,241,.10); border:1px dashed rgba(129,140,248,.45); line-height:1.7; }
.tbl{ width:100%; border-collapse:collapse; font-size:13px; }
.tbl th{ text-align:left; font-size:11px; letter-spacing:.08em; text-transform:uppercase; color:#94a3b8; padding:8px 10px; border-bottom:1px solid rgba(148,163,184,.18); }
.tbl td{ padding:10px; border-bottom:1px solid rgba(148,163,184,.08); color:#e2e8f0; }
.tbl td.r, .tbl th.r{ text-align:right; } .tbl .g{ color:#34d399; font-weight:700; } .tbl .y{ color:#fde047; font-weight:700; }
.route{ display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin:6px 0 12px; }
.route .arrow{ font-size:22px; color:#22d3ee; }
.route .b{ display:flex; align-items:center; gap:10px; }
.route .rate{ font-size:12px; color:#94a3b8; }
.route .rate b{ color:#fff; }
.bigstat{ font-family:'Outfit'; font-weight:800; font-size:28px; color:#fff; }
.success{ border-radius:18px; padding:16px 20px; margin-bottom:14px; color:#d1fae5; line-height:1.6;
  background:linear-gradient(135deg,rgba(52,211,153,.22),rgba(16,185,129,.08)); border:1.5px solid rgba(52,211,153,.6); }
.success b{ color:#fff; }
.insight{ display:flex; gap:10px; padding:10px 0; font-size:13px; color:#dbe4f3; line-height:1.55; border-bottom:1px solid rgba(148,163,184,.08); }
.insight:last-child{ border-bottom:none; } .insight b{ color:#fff; }

/* ---------- Terminal / API logs ---------- */
.term{ font-family:'JetBrains Mono',ui-monospace,SFMono-Regular,Consolas,monospace; font-size:10.5px; line-height:1.75; background:#04070f;
  border:1px solid rgba(148,163,184,.16); border-radius:12px; padding:10px 12px; max-height:290px; overflow:auto; color:#cbd5e1; word-break:break-all; }
.term .m-GET{ color:#38bdf8; } .term .m-POST{ color:#c084fc; } .term .ok{ color:#34d399; } .term .err{ color:#fb7185; } .term .dim{ color:#64748b; }

/* ---------- eKYC ---------- */
.stepper{ display:flex; align-items:center; gap:8px; margin:2px 0 16px; }
.stp{ display:flex; align-items:center; gap:8px; font-size:12.5px; font-weight:600; color:#64748b; }
.stp b{ width:26px; height:26px; border-radius:50%; display:grid; place-items:center; font-size:12px; background:rgba(148,163,184,.14); color:#94a3b8; }
.stp.active{ color:#fff; } .stp.active b{ background:linear-gradient(135deg,#6366f1,#22d3ee); color:#fff; box-shadow:0 0 18px rgba(99,102,241,.7); }
.stp.done{ color:#34d399; } .stp.done b{ background:#34d399; color:#04120c; }
.stp-line{ flex:1; height:2px; background:rgba(148,163,184,.18); border-radius:2px; min-width:14px; }
.face-wrap{ position:relative; width:210px; height:210px; margin:6px auto 16px; display:grid; place-items:center; }
.face-ring{ position:absolute; inset:0; border-radius:50%; padding:4px;
  background:conic-gradient(from 0deg,#6366f1,#22d3ee,#a855f7,#6366f1);
  -webkit-mask:linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0); -webkit-mask-composite:xor; mask-composite:exclude; }
.face-inner{ width:172px; height:172px; border-radius:50%; display:grid; place-items:center; font-size:76px; overflow:hidden; position:relative;
  background:radial-gradient(circle at 50% 35%,rgba(99,102,241,.35),rgba(15,23,42,.9)); }
.scan{ position:absolute; left:0; right:0; height:3px; top:0; background:linear-gradient(90deg,transparent,#22d3ee,transparent);
  box-shadow:0 0 14px #22d3ee; opacity:0; }
.face-wrap.scanning .face-ring{ animation:spin 1.1s linear infinite; }
.face-wrap.scanning .scan{ opacity:1; animation:scanY 1.1s ease-in-out infinite alternate; }
.face-wrap.ok .face-ring{ background:conic-gradient(#34d399,#22d3ee,#34d399); }
@keyframes spin{ to{ transform:rotate(360deg); } }
@keyframes scanY{ from{ top:0; } to{ top:100%; } }
.match{ display:flex; align-items:center; gap:16px; padding:14px 18px; border-radius:16px; margin-bottom:10px;
  background:rgba(52,211,153,.10); border:1px solid rgba(52,211,153,.45); }
.match-score{ font-family:'Outfit'; font-weight:800; font-size:34px; color:#34d399; }
.match-t{ font-weight:700; color:#fff; font-size:14px; } .match-s{ font-size:12px; color:#86efac; margin-top:2px; }
.hint{ padding:10px 14px; border-radius:12px; font-size:12.5px; color:#bae6fd; background:rgba(34,211,238,.08); border:1px solid rgba(34,211,238,.3); margin-bottom:10px; }

/* ---------- Streamlit widgets (dark override) ---------- */
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div, div[data-baseweb="textarea"]{
  background:rgba(15,23,42,.72) !important; border-color:rgba(148,163,184,.26) !important; border-radius:12px !important; }
div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within{
  border-color:#818cf8 !important; box-shadow:0 0 0 3px rgba(99,102,241,.28) !important; }
input, textarea{ color:#f1f5f9 !important; -webkit-text-fill-color:#f1f5f9 !important; background:transparent !important; }
input::placeholder{ color:#64748b !important; -webkit-text-fill-color:#64748b !important; }
div[data-baseweb="select"] *{ color:#f1f5f9 !important; }
div[data-baseweb="select"] svg{ fill:#94a3b8 !important; }
ul[role="listbox"], div[data-baseweb="popover"] ul{ background:#0f172a !important; }
li[role="option"]{ color:#e2e8f0 !important; } li[role="option"]:hover, li[aria-selected="true"]{ background:rgba(99,102,241,.25) !important; }
div[data-baseweb="slider"]{ filter:hue-rotate(238deg) saturate(1.15); }
div[data-testid="stSliderTickBarMin"], div[data-testid="stSliderTickBarMax"], div[data-testid="stSliderThumbValue"]{ color:#cbd5e1 !important; }

.stButton > button, [data-testid="stFormSubmitButton"] > button, button[data-testid^="stBaseButton"]{
  border-radius:12px !important; font-weight:600 !important; border:1px solid rgba(148,163,184,.28) !important;
  background:rgba(255,255,255,.04) !important; color:#e2e8f0 !important; transition:all .2s ease !important; }
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover, button[data-testid^="stBaseButton"]:hover{
  border-color:#818cf8 !important; transform:translateY(-1px); box-shadow:0 8px 24px rgba(99,102,241,.30) !important; color:#fff !important; }
button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"]{
  background:linear-gradient(135deg,#6366f1,#22d3ee) !important; border:none !important; color:#fff !important;
  box-shadow:0 10px 28px rgba(99,102,241,.45) !important; }
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover{
  filter:brightness(1.12); box-shadow:0 14px 34px rgba(34,211,238,.45) !important; }
button:disabled{ opacity:.45 !important; }

button[data-baseweb="tab"]{ color:#94a3b8 !important; font-weight:600 !important; font-size:14px !important; }
button[data-baseweb="tab"][aria-selected="true"]{ color:#fff !important; }
div[data-baseweb="tab-highlight"]{ background:linear-gradient(90deg,#6366f1,#22d3ee) !important; height:3px !important; border-radius:3px; }
div[data-baseweb="tab-border"]{ background:rgba(148,163,184,.14) !important; }
[data-testid="stExpander"]{ background:rgba(255,255,255,.03); border:1px solid rgba(148,163,184,.16) !important; border-radius:14px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{ color:#e2e8f0 !important; }
[data-testid="stAlert"]{ background:rgba(255,255,255,.05) !important; border:1px solid rgba(148,163,184,.25); border-radius:14px; }
[data-testid="stAlert"] *{ color:#e2e8f0 !important; }
[data-testid="stStatusWidget"], [data-testid="stStatus"]{ background:rgba(15,23,42,.7) !important; border:1px solid rgba(148,163,184,.2) !important; border-radius:14px; }
[data-testid="stForm"]{ border:none !important; padding:0 !important; }
::-webkit-scrollbar{ width:8px; height:8px; } ::-webkit-scrollbar-thumb{ background:rgba(148,163,184,.28); border-radius:8px; }

@media (max-width:768px){
  .block-container{ padding:1rem .8rem 2rem !important; }
  .page-title{ font-size:24px; } .tx-amt{ font-size:13px; } .tx-ic{ width:34px; height:34px; font-size:16px; }
  .hero-title{ font-size:38px; } .bc-bal{ font-size:19px; }
}
</style>
"""


def H(s: str) -> str:
    """Nén HTML về 1 dòng (tránh Markdown hiểu nhầm thụt lề là code block)."""
    return " ".join(line.strip() for line in s.strip().splitlines() if line.strip())


def stretch(fn) -> dict:
    """Tương thích mọi phiên bản Streamlit: width='stretch' (mới) hoặc use_container_width=True (cũ)."""
    try:
        if "width" in inspect.signature(fn).parameters:
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


BTN = stretch(st.button)
FORM_BTN = stretch(st.form_submit_button)
PLOT = stretch(st.plotly_chart)
esc = html.escape


def kcontainer(key: str):
    """Container có key (để CSS nhắm tới). Fallback nếu Streamlit quá cũ."""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


# =====================================================================================
# [3] MOCK OPEN BANKING API  —  giả lập OAuth 2.0 + độ trễ mạng + API Logs
# =====================================================================================
class MockOpenBankingAPI:
    """Giả lập cổng Open API của ngân hàng: OAuth 2.0 (authorization_code), đồng bộ số dư/giao dịch,
    chuyển tiền liên ngân hàng, webhook giao dịch mới và eKYC. Mọi request đều được ghi vào API Logs."""

    TOKEN_TTL = 3600
    SCOPES = "accounts:read transactions:read payments:write"

    # ---------------- nội bộ ----------------
    def _call(self, method: str, path: str, code: int = 200, sleep: float = 0.0, bank: str | None = None) -> float:
        """Thực thi 1 request giả lập, trả về latency (giây) và ghi log."""
        t0 = time.perf_counter()
        if sleep:
            time.sleep(sleep)  # mô phỏng độ trễ mạng
            latency = time.perf_counter() - t0
        else:
            latency = random.uniform(0.08, 0.46)
        ss.api_logs.append({"ts": datetime.now(), "method": method, "path": path, "code": code, "latency": latency, "bank": bank})
        del ss.api_logs[:-300]
        return latency

    @staticmethod
    def account_tail(bank_id: str) -> str:
        return str(1000 + (sum(ord(c) for c in bank_id) * 37) % 9000)

    # ---------------- eKYC ----------------
    def ekyc_verify_id(self, cccd: str) -> bool:
        self._call("POST", "/v1/ekyc/id-verify", 200)
        return True

    def ekyc_face_match(self) -> int:
        self._call("POST", "/v1/ekyc/face-match", 200, sleep=1.5)
        return 98

    def ekyc_verify_otp(self, otp: str) -> bool:
        ok = otp.strip() == OTP_DEMO
        self._call("POST", "/v1/ekyc/otp/verify", 200 if ok else 401)
        return ok

    # ---------------- OAuth 2.0 ----------------
    def authorize(self, bank_id: str) -> str:
        self._call("GET", f"/oauth2/authorize?response_type=code&client_id=openbank-ai&bank={bank_id}", 302, sleep=0.5, bank=bank_id)
        return uuid.uuid4().hex[:16]

    def exchange_token(self, bank_id: str, code: str) -> dict:
        self._call("POST", "/oauth2/token (grant_type=authorization_code)", 200, sleep=0.4, bank=bank_id)
        now = datetime.now()
        tok = {
            "access_token": str(uuid.uuid4()), "refresh_token": str(uuid.uuid4()), "token_type": "Bearer",
            "scope": self.SCOPES, "issued_at": now, "expires_at": now + timedelta(seconds=self.TOKEN_TTL),
        }
        ss.api_tokens[bank_id] = tok
        return tok

    def _ensure_token(self, bank_id: str) -> None:
        tok = ss.api_tokens.get(bank_id)
        if tok and tok["expires_at"] <= datetime.now():  # hết hạn -> refresh tự động
            self._call("POST", "/oauth2/token (grant_type=refresh_token)", 200, bank=bank_id)
            now = datetime.now()
            tok.update(access_token=str(uuid.uuid4()), issued_at=now, expires_at=now + timedelta(seconds=self.TOKEN_TTL))

    # ---------------- Dữ liệu tài khoản ----------------
    def sync_account(self, bank_id: str, history_days: int = 75) -> dict:
        """Đồng bộ số dư + lịch sử giao dịch (độ trễ 1.5s)."""
        self._ensure_token(bank_id)
        self._call("GET", "/v1/accounts/balance", 200, sleep=1.5, bank=bank_id)
        raw = self._generate_history(bank_id, history_days)
        self._call("GET", f"/v1/accounts/{self.account_tail(bank_id)}/transactions?days={history_days}&limit={len(raw)}", 200, bank=bank_id)
        return {"balance": BANKS[bank_id]["balance"], "transactions": raw}

    def refresh_balances(self, bank_ids: list[str]) -> None:
        time.sleep(1.5)
        for b in bank_ids:
            self._ensure_token(b)
            self._call("GET", "/v1/accounts/balance", 200, bank=b)

    def transfer(self, src: str, dst: str, amount: int) -> str:
        """Chuyển tiền liên ngân hàng (độ trễ 2s)."""
        self._ensure_token(src)
        self._ensure_token(dst)
        self._call("POST", "/v1/payments/transfer", 201, sleep=2.0, bank=src)
        return "FT" + datetime.now().strftime("%y%m%d") + str(random.randint(100000, 999999))

    def webhook_new_tx(self, bank_id: str, ambiguous: bool) -> dict:
        """Giả lập ngân hàng đẩy webhook giao dịch mới."""
        self._call("POST", "/v1/webhooks/transaction-created", 200, bank=bank_id)
        now = datetime.now()
        if ambiguous:
            desc = random.choice(AMBIGUOUS_POOL)
            amount = -int(round(random.randint(80_000, 1_800_000) / 1000) * 1000)
        elif random.random() < 0.12:
            desc = random.choice(CREDIT_POOL)
            amount = int(round(random.randint(300_000, 6_000_000) / 1000) * 1000)
        else:
            cat = random.choices(SPEND_CATS, weights=SPEND_WEIGHTS)[0]
            desc = random.choice(TRAIN_SAMPLES[cat])
            if random.random() < 0.5:
                desc += f" {random.randint(100, 9999)}"
            lo, hi = AMOUNT_RANGES[cat]
            amount = -int(round(random.triangular(lo, hi, lo + (hi - lo) * 0.25) / 1000) * 1000)
        return {"bank": bank_id, "desc": desc, "amount": amount, "ts": now}

    # ---------------- Sinh lịch sử giao dịch (cố định theo từng ngân hàng để demo ổn định) ----------------
    @staticmethod
    def _generate_history(bank_id: str, days: int) -> list[dict]:
        rng = random.Random(f"obai-demo-{bank_id}")
        now = datetime.now()

        def stamp(day_offset: int) -> datetime:
            base = now - timedelta(days=day_offset)
            ts = base.replace(hour=rng.randint(7, 22), minute=rng.randint(0, 59), second=rng.randint(0, 59))
            return ts if ts <= now else now - timedelta(minutes=rng.randint(20, 400))

        out: list[dict] = []
        for cat in rng.choices(SPEND_CATS, weights=SPEND_WEIGHTS, k=rng.randint(38, 48)):
            desc = rng.choice(TRAIN_SAMPLES[cat])
            if rng.random() < 0.5:
                desc += f" {rng.randint(100, 9999)}"
            lo, hi = AMOUNT_RANGES[cat]
            amount = int(round(rng.triangular(lo, hi, lo + (hi - lo) * 0.22) / 1000) * 1000)
            out.append({"bank": bank_id, "desc": desc, "amount": -amount, "ts": stamp(rng.randint(0, days - 1))})
        if bank_id == "vcb":  # lương hàng tháng
            for d in (6, 36, 66):
                month = (now - timedelta(days=d)).month
                out.append({"bank": bank_id, "desc": f"LUONG THANG {month} CTY ABC", "amount": 18_500_000, "ts": stamp(d)})
        else:
            out.append({"bank": bank_id, "desc": "LAI TIET KIEM QUY", "amount": rng.randint(150, 420) * 1000, "ts": stamp(rng.randint(3, 40))})
            out.append({"bank": bank_id, "desc": "hoan tien shopee", "amount": rng.randint(80, 320) * 1000, "ts": stamp(rng.randint(2, 60))})
        return out


# =====================================================================================
# [4] AI ENGINE  —  TF-IDF + Logistic Regression  +  Rule-based fallback (tiếng Việt không dấu)
# =====================================================================================
def normalize(text: str) -> str:
    """Chuẩn hoá: lowercase, bỏ dấu tiếng Việt, bỏ ký tự đặc biệt."""
    s = str(text).lower().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_digits(n: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", " ", n)).strip()


class AIClassifier:
    """Phân loại giao dịch. Độ tự tin (confidence) là kết hợp giữa xác suất ML và khớp luật."""

    def __init__(self) -> None:
        rng = random.Random(7)
        X, y = [], []
        for cat, items in TRAIN_SAMPLES.items():  # data augmentation nhẹ
            for it in items:
                n = normalize(it)
                for variant in (n, f"{n} {rng.randint(100, 9999)}", f"thanh toan {n}"):
                    X.append(variant)
                    y.append(cat)
        self.pipe = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
            ("clf", LogisticRegression(C=25, max_iter=3000)),
        ])
        self.pipe.fit(X, y)
        self.classes = list(self.pipe.classes_)

    @staticmethod
    def rule_match(n: str, allow_income: bool) -> tuple[str | None, str]:
        best_cat, best_kw = None, ""
        for cat, kws in RULES.items():
            if cat == INCOME and not allow_income:
                continue
            for kw in kws:
                if len(kw) > len(best_kw) and re.search(rf"(?:^| ){re.escape(kw)}(?: |$)", n):
                    best_cat, best_kw = cat, kw
        return best_cat, best_kw

    def predict(self, desc: str, credit: bool = False, memory: dict | None = None) -> dict:
        n = normalize(desc)
        # 0) Bộ nhớ từ phản hồi của người dùng (Human-in-the-loop)
        key = _strip_digits(n)
        if memory and key in memory:
            return {"cat": memory[key], "conf": 1.0, "source": "Human feedback"}

        proba = self.pipe.predict_proba([n])[0].copy()
        inc = self.classes.index(INCOME)

        # 1) Giao dịch tiền VÀO
        if credit:
            p = float(proba[inc])
            conf = 0.96 if p >= 0.5 else 0.55 + 0.8 * p
            return {"cat": INCOME, "conf": min(conf, 0.99), "source": "TF-IDF + LogReg"}

        # 2) Giao dịch tiền RA: loại bỏ lớp "Thu nhập" rồi chuẩn hoá lại xác suất
        proba[inc] = 0.0
        proba /= proba.sum()
        i = int(np.argmax(proba))
        ml_cat, ml_conf = self.classes[i], float(proba[i])
        rule_cat, _kw = self.rule_match(n, allow_income=False)

        if rule_cat and rule_cat == ml_cat:  # ML và luật đồng thuận -> rất chắc chắn
            return {"cat": ml_cat, "conf": min(0.99, 0.90 + 0.09 * ml_conf), "source": "ML + Rule"}
        if rule_cat and ml_conf < 0.60:      # ML yếu, luật rõ ràng -> dùng Rule-based fallback
            return {"cat": rule_cat, "conf": 0.90, "source": "Rule-based fallback"}
        if rule_cat:                         # ML tự tin nhưng mâu thuẫn luật -> hạ độ tự tin
            return {"cat": ml_cat, "conf": min(ml_conf * 0.8, 0.84), "source": "ML (xung đột luật)"}
        if ml_conf < 0.30:                   # không có luật, ML cũng không chắc
            return {"cat": "Khác", "conf": ml_conf, "source": "TF-IDF + LogReg"}
        return {"cat": ml_cat, "conf": min(ml_conf, 0.99), "source": "TF-IDF + LogReg"}


@st.cache_resource(show_spinner=False)
def get_classifier() -> AIClassifier:
    return AIClassifier()


def ingest(raw_list: list[dict], clf: AIClassifier) -> list[dict]:
    """Nhận giao dịch thô từ Open API -> AI phân loại -> lưu vào state."""
    new = []
    for r in raw_list:
        credit = r["amount"] > 0
        pred = clf.predict(r["desc"], credit=credit, memory=ss.corrections)
        ss.seq += 1
        rec = {
            "id": ss.seq, "bank": r["bank"], "desc": r["desc"], "amount": int(r["amount"]),
            "cat": pred["cat"], "conf": float(pred["conf"]), "kind": "income" if credit else "expense",
            "ts": r["ts"], "reviewed": pred["source"].startswith("Human"), "source": pred["source"],
        }
        ss.txs.append(rec)
        new.append(rec)
    ss.txs.sort(key=lambda t: t["ts"], reverse=True)
    return new


def correction_options(tx: dict) -> list[str]:
    return ["Thu nhập", "Tiết kiệm", "Khác"] if tx["amount"] > 0 else SPEND_CATS + ["Tiết kiệm", "Khác"]


def apply_correction(tx_id: int) -> None:
    """Callback HITL: người dùng sửa danh mục -> độ tự tin nhảy lên 100% + AI ghi nhớ."""
    tx = next((t for t in ss.txs if t["id"] == tx_id), None)
    if not tx:
        return
    new_cat = ss.get(f"fix_sel_{tx_id}", tx["cat"])
    old_conf = round(tx["conf"] * 100)
    tx.update(cat=new_cat, conf=1.0, reviewed=True, source="Human-in-the-loop")
    tx["kind"] = "transfer" if new_cat == "Tiết kiệm" else ("income" if tx["amount"] > 0 else "expense")
    ss.corrections[_strip_digits(normalize(tx["desc"]))] = new_cat
    st.toast(f"Đã cập nhật «{new_cat}» · Độ tự tin AI: {old_conf}% → 100%. AI đã ghi nhớ mẫu này!", icon="🧠")


def simulate_new_transaction() -> None:
    """Callback nút 'Mô phỏng giao dịch mới'."""
    cids = connected_ids()
    if not cids:
        return
    api = MockOpenBankingAPI()
    bid = random.choice(cids)
    ambiguous = ss.sim_count % 3 == 0  # lần 1, 4, 7... luôn là giao dịch mập mờ để demo HITL
    ss.sim_count += 1
    raw = api.webhook_new_tx(bid, ambiguous)
    ss.balances[bid] += raw["amount"]
    rec = ingest([raw], get_classifier())[0]
    flag = " ⚠️ độ tự tin thấp" if rec["conf"] < AI_THRESHOLD else ""
    st.toast(f"Webhook {BANKS[bid]['short']}: «{rec['desc']}» → {rec['cat']} ({round(rec['conf'] * 100)}%){flag}", icon="📡")


# =====================================================================================
# [5] FORECAST  —  Weighted Average (3:2:1) + Damped Trend (50%) + CI 90%
# =====================================================================================
def get_df() -> pd.DataFrame:
    cols = ["id", "bank", "desc", "amount", "cat", "conf", "kind", "ts", "reviewed", "source"]
    if not ss.txs:
        return pd.DataFrame(columns=cols + ["day", "spend"])
    df = pd.DataFrame(ss.txs)
    df["ts"] = pd.to_datetime(df["ts"])
    df["day"] = df["ts"].dt.normalize()
    df["spend"] = np.where(df["kind"] == "expense", -df["amount"], 0).astype(float)
    return df


def compute_forecast(df: pd.DataFrame, horizon: int = 30) -> dict | None:
    exp = df[df["kind"] == "expense"] if not df.empty else df
    if len(exp) < 10:
        return None
    today = pd.Timestamp(datetime.now().date())
    span = int(min(max((today - exp["day"].min()).days + 1, 15), 90))
    idx = pd.date_range(end=today, periods=span, freq="D")
    arr = exp.groupby("day")["spend"].sum().reindex(idx, fill_value=0.0).to_numpy(dtype=float)

    recent, mid, old = arr[-15:], arr[-30:-15], arr[:-30]
    r = float(recent.mean())
    m = float(mid.mean()) if mid.size else r
    o = float(old.mean()) if old.size else m
    base = (3 * r + 2 * m + 1 * o) / 6.0                              # Weighted average 3:2:1 (đ/ngày)

    ratio = r / m if m > 0 else 1.0
    ratio_c = float(np.clip(ratio, 0.5, 1.8))
    h = np.arange(1, horizon + 1)
    mult = 1 + 0.5 * (ratio_c - 1) * (1 - 0.92 ** h)                  # Damped trend: chỉ áp dụng 50% xu hướng, bão hoà dần
    f_daily = base * mult
    cum = np.cumsum(f_daily)

    window = arr[-60:]
    sd = float(window.std(ddof=1)) if window.size > 1 else base * 0.8
    sd = sd if sd > 0 else base * 0.5
    margin = 1.645 * sd * np.sqrt(h)                                  # CI 90%: z = 1.645, sai số tích luỹ ~ sqrt(h)

    past = arr[-30:]
    if past.size < 30:
        past = np.pad(past, (30 - past.size, 0))
    past_cum = np.cumsum(past)
    total = float(cum[-1])
    trend = "tăng" if ratio > 1.1 else "giảm" if ratio < 0.9 else "ổn định"
    return {
        "base": base, "r": r, "m": m, "o": o, "ratio": ratio, "trend": trend, "trend_pct": (ratio - 1) * 100,
        "total": total, "low": max(total - float(margin[-1]), 0.0), "high": total + float(margin[-1]),
        "cum": cum, "margin": margin, "sd": sd, "past_cum": past_cum, "S": float(past_cum[-1]),
        "dates_past": pd.date_range(end=today, periods=30, freq="D"),
        "dates_f": pd.date_range(start=today + pd.Timedelta(days=1), periods=horizon, freq="D"),
        "today": today, "n_exp": int(len(exp)), "span": span,
        "sum_recent": float(recent.sum()), "sum_mid": float(mid.sum()) if mid.size else float(recent.sum()),
        "sum_old": float(old.sum()), "n_old": int(old.size),
    }


# =====================================================================================
# [6] CASHFLOW OPTIMIZATION  —  Reserve động + gợi ý chuyển tiền giữa các NH ĐÃ KẾT NỐI
# =====================================================================================
def build_cashflow_plan(fc: dict | None, cids: list[str]) -> dict:
    """Reserve = Forecast mức cao (CI 90%) + Buffer 2tr.  Idle = Số dư − Reserve (phân bổ theo tỷ trọng số dư)."""
    high = fc["high"] if fc else 10_000_000
    reserve = int(math.ceil((high + RESERVE_BUFFER) / 100_000) * 100_000)
    best = max(cids, key=lambda b: BANKS[b]["savings"])               # NH lãi suất cao nhất trong số đã kết nối
    sources = [b for b in cids if b != best]
    pool = sum(ss.balances[b] for b in sources)
    rows, suggestions = [], []
    for b in sources:
        bal = ss.balances[b]
        res_i = min(bal, reserve * bal / pool) if pool > 0 else bal
        idle = max(int((bal - res_i) // 100_000 * 100_000), 0)
        rows.append({"bank": b, "balance": bal, "reserve": res_i, "idle": idle})
        sid = f"{b}->{best}"
        gap = BANKS[best]["savings"] - BANKS[b]["checking"]
        if idle >= 3_000_000 and gap >= 1.0 and sid not in ss.dismissed:
            suggestions.append({
                "id": sid, "src": b, "dst": best, "balance": bal, "reserve": res_i, "idle": idle,
                "from_rate": BANKS[b]["checking"], "to_rate": BANKS[best]["savings"],
                "gain": idle * gap / 100,
            })
    suggestions.sort(key=lambda s: -s["gain"])
    return {"reserve": reserve, "high": high, "buffer": RESERVE_BUFFER, "best": best, "rows": rows, "suggestions": suggestions}


def execute_transfer(sug: dict, amount: int, ref: str) -> None:
    """Trừ NH nguồn, cộng NH đích, ghi giao dịch & cộng doanh thu Affiliate 0.5%."""
    src, dst = sug["src"], sug["dst"]
    ss.balances[src] -= amount
    ss.balances[dst] += amount
    fee = int(round(amount * AFFILIATE_RATE))
    ss.revenue += fee
    now = datetime.now()
    for bank, amt, desc in ((src, -amount, f"CHUYEN TIEN TOI UU -> {BANKS[dst]['short']} {ref}"),
                            (dst, amount, f"NHAN TIEN TOI UU <- {BANKS[src]['short']} {ref}")):
        ss.seq += 1
        ss.txs.append({"id": ss.seq, "bank": bank, "desc": desc, "amount": amt, "cat": "Tiết kiệm", "conf": 1.0,
                       "kind": "transfer", "ts": now, "reviewed": True, "source": "Open API"})
    ss.txs.sort(key=lambda t: t["ts"], reverse=True)
    rec = {"ts": now, "ref": ref, "src": src, "dst": dst, "amount": amount, "from_rate": sug["from_rate"],
           "to_rate": sug["to_rate"], "gain": amount * (sug["to_rate"] - sug["from_rate"]) / 100, "fee": fee}
    ss.transfers.append(rec)
    ss.last_transfer = rec


# =====================================================================================
# [7] STATE & TIỆN ÍCH
# =====================================================================================
DEFAULT_STATE = {
    "ekyc_verified": False, "ekyc_step": 1, "face_done": False,
    "ekyc": {"name": "", "cccd": "", "dob": None, "face": 0},
    "connections": {}, "balances": {}, "txs": [], "seq": 0, "revenue": 0, "transfers": [],
    "dismissed": set(), "corrections": {}, "sim_count": 0, "last_transfer": None,
    "pending_connect": None, "pending_resync": False, "api_logs": [], "api_tokens": {},
}


def init_state() -> None:
    for k, v in DEFAULT_STATE.items():
        if k not in ss:
            ss[k] = copy.deepcopy(v)


def reset_demo() -> None:
    for k in list(ss.keys()):
        del ss[k]


def connected_ids() -> list[str]:
    return [b for b in BANK_ORDER if ss.connections.get(b)]


def request_connect(bank_id: str) -> None:
    ss.pending_connect = bank_id


def request_resync() -> None:
    ss.pending_resync = True


def goto_step(n: int) -> None:
    ss.ekyc_step = n
    if n < 2:
        ss.face_done = False


def fmt(n: float) -> str:
    return f"{int(round(n)):,}".replace(",", ".") + "đ"


def fmt_m(n: float) -> str:
    return f"{n / 1_000_000:.1f}".replace(".", ",") + " tr"


def rate(x: float) -> str:
    return f"{x:.1f}".replace(".", ",") + "%"


def calc_age(dob: date) -> int:
    t = date.today()
    return t.year - dob.year - ((t.month, t.day) < (dob.month, dob.day))


def initials(name: str) -> str:
    parts = name.split()
    return (parts[0][0] + parts[-1][0]).upper() if len(parts) > 1 else name[:2].upper()


def bank_chip(bid: str) -> str:
    b = BANKS[bid]
    return f'<span class="bchip" style="background:linear-gradient(135deg,{b["c1"]},{b["c2"]})">{b["short"]}</span>'


def metric_card(label: str, value: str, sub: str, accent: str = "indigo") -> str:
    return H(f"""<div class="mcard ac-{accent}"><div class="mcard-label">{label}</div>
        <div class="mcard-value">{value}</div><div class="mcard-sub">{sub}</div></div>""")


def style_fig(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=6, r=6, t=26, b=6), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12), showlegend=legend,
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="#6366f1", font=dict(color="#f1f5f9")),
        legend=dict(orientation="h", y=1.10, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.10)", zeroline=False, linecolor="rgba(148,163,184,.22)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)", zeroline=False)
    return fig


def show_plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, **PLOT)


# =====================================================================================
# [8] UI
# =====================================================================================
# ---------------------------------- eKYC ----------------------------------
def face_frame(state: str) -> str:
    icon = "✅" if state == "ok" else "🙂"
    return H(f"""<div class="face-wrap {state}"><div class="face-ring"></div>
        <div class="face-inner">{icon}<div class="scan"></div></div></div>""")


def stepper_html(step: int) -> str:
    labels = ["Thông tin CCCD", "FaceID", "Xác thực OTP"]
    parts = []
    for i, lb in enumerate(labels, start=1):
        cls = "done" if i < step else "active" if i == step else ""
        parts.append(f'<div class="stp {cls}"><b>{"✓" if i < step else i}</b>{lb}</div>')
        if i < len(labels):
            parts.append('<div class="stp-line"></div>')
    return f'<div class="stepper">{"".join(parts)}</div>'


def render_ekyc_page(api: MockOpenBankingAPI) -> None:
    left, right = st.columns([1.08, 1], gap="large")
    with left:
        st.markdown(H("""
        <div class="hero">
          <div class="hero-eyebrow">LOOM · AI FINANCIAL COPILOT</div>
          <div class="hero-title">Một ứng dụng.<br><span class="grad">Mọi ngân hàng.</span></div>
          <div class="hero-sub">Kết nối an toàn qua Open API chuẩn OAuth 2.0. AI tự phân loại chi tiêu, dự báo dòng tiền
          và gợi ý chuyển tiền sang ngân hàng có lãi suất tốt hơn - chỉ giữa các ngân hàng bạn đã liên kết.</div>
          <div style="height:12px"></div>
          <div class="feat"><i>🔐</i><div><b>OAuth 2.0 · không lưu mật khẩu</b><br><span class="dim">Không Screen Scraping, bạn toàn quyền thu hồi consent.</span></div></div>
          <div class="feat"><i>🤖</i><div><b>AI phân loại giao dịch tiếng Việt</b><br><span class="dim">TF-IDF + Logistic Regression, fallback rule-based, Human-in-the-loop.</span></div></div>
          <div class="feat"><i>🔮</i><div><b>Dự báo chi tiêu 30 ngày</b><br><span class="dim">Weighted Average + Damped Trend, khoảng tin cậy 90%.</span></div></div>
          <div class="feat"><i>💸</i><div><b>Tối ưu dòng tiền tự động</b><br><span class="dim">Reserve động theo dự báo, chỉ đề xuất tiền thực sự nhàn rỗi.</span></div></div>
          <div class="chips" style="margin-top:18px"><span class="chip ok">● OAuth 2.0</span><span class="chip ind">eKYC · NĐ 59/2022</span>
          <span class="chip">Nghị định 13/2023 (bảo vệ dữ liệu)</span></div>
        </div>"""), unsafe_allow_html=True)

    with right:
        with kcontainer("glass_ekyc"):
            step = ss.ekyc_step
            st.markdown('<div class="card-title">🪪 Xác thực danh tính (eKYC)</div>'
                        '<div class="card-sub">Bắt buộc trước khi kết nối ngân hàng · Demo mô phỏng</div>', unsafe_allow_html=True)
            st.markdown(stepper_html(step), unsafe_allow_html=True)
            if step == 1:
                _ekyc_step1(api)
            elif step == 2:
                _ekyc_step2(api)
            else:
                _ekyc_step3(api)


def _ekyc_step1(api: MockOpenBankingAPI) -> None:
    saved = ss.ekyc
    with st.form("ekyc_form_1", border=False):
        name = st.text_input("Họ và tên (theo CCCD)", value=saved["name"], placeholder="NGUYỄN VĂN AN")
        cccd = st.text_input("Số CCCD (12 chữ số)", value=saved["cccd"], max_chars=12, placeholder="001203004567")
        dob = st.date_input("Ngày sinh", value=saved["dob"] or date(2000, 1, 1), min_value=date(1920, 1, 1),
                            max_value=date.today(), format="DD/MM/YYYY")
        submitted = st.form_submit_button("Tiếp tục  →  Xác thực khuôn mặt", type="primary", **FORM_BTN)
    if submitted:
        errs = []
        if len(name.strip().split()) < 2:
            errs.append("Vui lòng nhập đầy đủ họ và tên (ít nhất 2 từ).")
        if not re.fullmatch(r"\d{12}", cccd.strip()):
            errs.append("Số CCCD phải gồm đúng 12 chữ số.")
        age = calc_age(dob)
        if age < 18:
            errs.append(f"Bạn mới {age} tuổi - cần đủ 18 tuổi trở lên để sử dụng dịch vụ.")
        if errs:
            for e in errs:
                st.error(e)
        else:
            api.ekyc_verify_id(cccd.strip())
            ss.ekyc.update(name=name.strip().upper(), cccd=cccd.strip(), dob=dob)
            ss.ekyc_step = 2
            st.rerun()


def _ekyc_step2(api: MockOpenBankingAPI) -> None:
    st.markdown("**Bước 2 · Quét khuôn mặt (FaceID)**")
    st.caption("Giữ khuôn mặt trong khung hình, đủ ánh sáng, không đeo khẩu trang.")
    frame = st.empty()
    if not ss.face_done:
        frame.markdown(face_frame("idle"), unsafe_allow_html=True)
        if st.button("📸  Bắt đầu quét FaceID", type="primary", key="face_scan", **BTN):
            frame.markdown(face_frame("scanning"), unsafe_allow_html=True)
            with st.spinner("Đang quét FaceID & đối chiếu với ảnh CCCD..."):
                ss.ekyc["face"] = api.ekyc_face_match()  # sleep 1.5s
            ss.face_done = True
            st.rerun()
    else:
        frame.markdown(face_frame("ok"), unsafe_allow_html=True)
        st.markdown(H(f"""<div class="match"><div class="match-score">{ss.ekyc['face']}%</div>
            <div><div class="match-t">Độ khớp khuôn mặt với ảnh CCCD</div>
            <div class="match-s">✓ Liveness · ✓ Anti-spoofing · ✓ Face-match</div></div></div>"""), unsafe_allow_html=True)
        st.button("Tiếp tục  →  Nhập mã OTP", type="primary", key="face_next", on_click=goto_step, args=(3,), **BTN)
    st.button("←  Quay lại", key="back_1", on_click=goto_step, args=(1,), **BTN)


def _ekyc_step3(api: MockOpenBankingAPI) -> None:
    st.markdown("**Bước 3 · Xác thực mã OTP**")
    st.caption(f"Mã OTP đã được gửi tới số điện thoại đăng ký CCCD của {ss.ekyc['name']}.")
    st.markdown(f'<div class="hint">🔑 Mã OTP demo mặc định: <b>{OTP_DEMO}</b></div>', unsafe_allow_html=True)
    with st.form("ekyc_form_3", border=False):
        otp = st.text_input("Nhập mã OTP (6 chữ số)", max_chars=6, placeholder="• • • • • •")
        ok = st.form_submit_button("Xác nhận & hoàn tất eKYC", type="primary", **FORM_BTN)
    if ok:
        if api.ekyc_verify_otp(otp):
            ss.ekyc_verified = True
            st.toast("Xác thực eKYC thành công! Bạn có thể kết nối ngân hàng.", icon="✅")
            st.rerun()
        else:
            st.error("Mã OTP không chính xác. Vui lòng nhập lại (mặc định 123456).")
    st.button("←  Quay lại", key="back_2", on_click=goto_step, args=(2,), **BTN)


# ---------------------------------- Kết nối ngân hàng (OAuth flow) ----------------------------------
def process_pending(api: MockOpenBankingAPI, clf: AIClassifier) -> None:
    bid = ss.pending_connect
    if bid:
        ss.pending_connect = None
        bank = BANKS[bid]
        with st.status(f"Đang kết nối {bank['name']} qua OAuth 2.0...", expanded=True) as status:
            st.write(f"🔀 Chuyển hướng tới cổng uỷ quyền của **{bank['name']}**...")
            code = api.authorize(bid)
            st.write(f"✅ Người dùng cấp quyền · scope: `{api.SCOPES}`")
            tok = api.exchange_token(bid, code)
            st.write(f"🎫 Nhận `access_token` **{tok['access_token'][:13]}…** · hết hạn sau 60 phút")
            with st.spinner("Đang đồng bộ qua Open API..."):
                data = api.sync_account(bid)  # time.sleep(1.5)
            ss.connections[bid] = True
            ss.balances[bid] = data["balance"]
            ingest(data["transactions"], clf)
            status.update(label=f"Đã kết nối {bank['name']} · {len(data['transactions'])} giao dịch được đồng bộ",
                          state="complete", expanded=False)
        st.toast(f"Kết nối {bank['name']} thành công!", icon="🔗")
    if ss.pending_resync:
        ss.pending_resync = False
        with st.spinner("Đang đồng bộ qua Open API..."):
            api.refresh_balances(connected_ids())
        st.toast("Đã đồng bộ lại số dư tất cả ngân hàng.", icon="🔄")


# ---------------------------------- Sidebar ----------------------------------
def render_api_logs() -> None:
    logs = ss.api_logs[-16:][::-1]
    if not logs:
        st.caption("Chưa có request nào.")
        return
    lines = []
    for lg in logs:
        cls = "ok" if lg["code"] < 400 else "err"
        bank = f' <span class="dim">· {BANKS[lg["bank"]]["short"]}</span>' if lg["bank"] else ""
        lines.append(
            f'<div><span class="dim">{lg["ts"]:%H:%M:%S}</span> <span class="m-{lg["method"]}">[{lg["method"]}]</span> '
            f'{esc(lg["path"])} - <span class="{cls}">{STATUS_TEXT.get(lg["code"], lg["code"])}</span> - {lg["latency"]:.1f}s{bank}</div>')
    st.markdown(f'<div class="term">{"".join(lines)}</div>', unsafe_allow_html=True)
    if ss.api_tokens:
        rows = []
        for b, t in ss.api_tokens.items():
            left = max(int((t["expires_at"] - datetime.now()).total_seconds()), 0)
            rows.append(f'<div><span class="m-POST">{BANKS[b]["short"]}</span> {t["access_token"][:13]}… '
                        f'<span class="dim">exp {left // 60:02d}:{left % 60:02d}</span></div>')
        st.markdown('<div class="side-title" style="margin-top:12px">Access tokens</div>'
                    f'<div class="term" style="max-height:130px">{"".join(rows)}</div>', unsafe_allow_html=True)


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(H("""<div class="brand"><div class="brand-logo">🏦</div><div>
            <div class="brand-name"><span class="grad">Loom</span></div>
            <div class="brand-tag">MULTI-BANK FINANCIAL COPILOT</div></div></div>"""), unsafe_allow_html=True)

        if ss.ekyc_verified:  # Avatar người dùng
            e = ss.ekyc
            palettes = [("#6366f1", "#22d3ee"), ("#a855f7", "#ec4899"), ("#f59e0b", "#ef4444"), ("#10b981", "#3b82f6")]
            c1, c2 = palettes[sum(ord(c) for c in e["name"]) % len(palettes)]
            st.markdown(H(f"""<div class="profile"><div class="avatar" style="background:linear-gradient(135deg,{c1},{c2})">{esc(initials(e['name']))}</div>
                <div><div class="p-name">{esc(e['name'])}</div><div class="p-meta">CCCD ••••••••{e['cccd'][-4:]} · {e['dob']:%d/%m/%Y}</div>
                <span class="p-badge">✓ eKYC · FaceID {e['face']}%</span></div></div>"""), unsafe_allow_html=True)
        else:
            st.markdown('<div class="locked">🔒 <b>Chưa xác thực eKYC.</b><br>Hoàn tất 3 bước eKYC để mở khoá chức năng kết nối ngân hàng.</div>',
                        unsafe_allow_html=True)

        st.markdown('<div class="side-title">Ngân hàng liên kết</div>', unsafe_allow_html=True)
        for bid in BANK_ORDER:
            b = BANKS[bid]
            on = bool(ss.connections.get(bid))
            status = f'<div class="bstat on">● Đã kết nối · {fmt_m(ss.balances[bid])}</div>' if on else \
                     f'<div class="bstat">{"Sẵn sàng kết nối" if ss.ekyc_verified else "🔒 Cần eKYC"}</div>'
            c_info, c_btn = st.columns([2.3, 1.2], vertical_alignment="center")
            c_info.markdown(f'<div class="brow">{bank_chip(bid)}<div><div class="bname">{b["name"]}</div>{status}</div></div>', unsafe_allow_html=True)
            if ss.ekyc_verified and not on:  # Nút kết nối CHỈ hiện sau khi eKYC xong
                c_btn.button("Kết nối", key=f"sb_conn_{bid}", on_click=request_connect, args=(bid,), **BTN)
            elif on:
                c_btn.markdown('<div class="live">LIVE</div>', unsafe_allow_html=True)

        st.markdown('<div class="side-title">Thao tác</div>', unsafe_allow_html=True)
        has = bool(connected_ids())
        st.button("📡  Mô phỏng giao dịch mới", key="sb_sim", type="primary", on_click=simulate_new_transaction, disabled=not has, **BTN)
        st.button("🔄  Đồng bộ lại số dư", key="sb_sync", on_click=request_resync, disabled=not has, **BTN)
        st.button("↺  Reset demo", key="sb_reset", on_click=reset_demo, **BTN)

        with st.expander("🛰️  API Logs", expanded=False):
            render_api_logs()
        st.caption("🔒 Demo mô phỏng · Open API & OAuth 2.0 · Mock Data")


# ---------------------------------- Header / Empty state ----------------------------------
def render_header() -> None:
    st.markdown(H(f"""<div class="topbar"><div><div class="page-title">Xin chào, <span class="grad">{esc(ss.ekyc['name'].split()[-1].title())}</span> 👋</div>
        <div class="page-sub">Tổng quan tài chính hợp nhất từ {len(connected_ids())} ngân hàng · cập nhật {datetime.now():%H:%M, %d/%m/%Y}</div></div>
        <div class="chips"><span class="chip ok">● OAuth 2.0 active</span><span class="chip ind">eKYC ✓</span>
        <span class="chip">AI: TF-IDF + LogReg</span></div></div>"""), unsafe_allow_html=True)


def render_empty_state() -> None:
    st.markdown(H("""<div class="topbar"><div><div class="page-title">Kết nối ngân hàng <span class="grad">đầu tiên</span></div>
        <div class="page-sub">eKYC đã hoàn tất ✓ · Chọn ngân hàng để cấp quyền qua OAuth 2.0 và bắt đầu đồng bộ dữ liệu.</div></div></div>"""), unsafe_allow_html=True)
    cols = st.columns(len(BANK_ORDER))
    for col, bid in zip(cols, BANK_ORDER):
        b = BANKS[bid]
        with col:
            st.markdown(H(f"""<div class="bankcard" style="--b1:{b['c1']};--b2:{b['c2']}"><div class="bc-top">{bank_chip(bid)}
                <div><div class="bc-name">{b['name']}</div><div class="bc-acc">Open API ready</div></div></div>
                <div class="bc-meta" style="margin-top:14px"><span>Tiết kiệm {rate(b['savings'])}</span></div></div>"""), unsafe_allow_html=True)
            st.button("Kết nối", key=f"main_conn_{bid}", type="primary", on_click=request_connect, args=(bid,), **BTN)
    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    st.info("💡 ")


# ---------------------------------- HITL alerts ----------------------------------
def render_hitl_alerts() -> None:
    pending = [t for t in ss.txs if t["kind"] != "transfer" and t["conf"] < AI_THRESHOLD and not t.get("reviewed")]
    if not pending:
        return
    for tx in pending[:2]:
        icon = CAT_META.get(tx["cat"], CAT_META["Khác"])[0]
        opts = correction_options(tx)
        with kcontainer(f"warnbox_{tx['id']}"):
            st.markdown(H(f"""<div class="warn-title">⚠️ Cảnh báo: AI chưa chắc chắn về giao dịch này. Bạn có muốn sửa lại danh mục?</div>
                <div class="warn-desc"><b>{esc(tx['desc'])}</b> · {BANKS[tx['bank']]['short']} · {'+' if tx['amount'] > 0 else '−'}{fmt(abs(tx['amount']))}
                · {tx['ts']:%d/%m %H:%M}<br>AI đoán: {icon} <b>{tx['cat']}</b> với độ tự tin <b>{round(tx['conf'] * 100)}%</b> (ngưỡng tin cậy {round(AI_THRESHOLD * 100)}%)</div>"""),
                        unsafe_allow_html=True)
            c1, c2 = st.columns([3, 1.3], vertical_alignment="bottom")
            c1.selectbox("Danh mục đúng", opts, index=opts.index(tx["cat"]) if tx["cat"] in opts else 0,
                         key=f"fix_sel_{tx['id']}", label_visibility="collapsed")
            c2.button("✓  Cập nhật danh mục", key=f"fix_btn_{tx['id']}", type="primary", on_click=apply_correction, args=(tx["id"],), **BTN)
    if len(pending) > 2:
        st.caption(f"…và {len(pending) - 2} giao dịch khác đang chờ bạn xác nhận (xem tab Giao dịch & AI).")


# ---------------------------------- Metrics ----------------------------------
def render_metrics(df: pd.DataFrame, fc: dict | None) -> None:
    cids = connected_ids()
    total = sum(ss.balances[b] for b in cids)
    now = pd.Timestamp(datetime.now())
    exp = df[df["kind"] == "expense"]
    cur = float(exp[exp["ts"] >= now - pd.Timedelta(days=30)]["spend"].sum())
    prev = float(exp[(exp["ts"] < now - pd.Timedelta(days=30)) & (exp["ts"] >= now - pd.Timedelta(days=60))]["spend"].sum())
    if prev > 0:
        ch = (cur - prev) / prev * 100
        pill = f'<span class="pill {"up" if ch > 3 else "down" if ch < -3 else "flat"}">{"▲" if ch > 0 else "▼"} {abs(ch):.0f}%</span> so với 30 ngày trước'
    else:
        pill = "Chưa đủ dữ liệu so sánh"
    c = st.columns(4)
    c[0].markdown(metric_card("Tổng tài sản", fmt(total), f"{len(cids)} ngân hàng · đồng bộ Open API", "indigo"), unsafe_allow_html=True)
    c[1].markdown(metric_card("Chi tiêu 30 ngày", fmt(cur), pill, "violet"), unsafe_allow_html=True)
    if fc:
        c[2].markdown(metric_card("Dự báo 30 ngày tới", fmt(fc["total"]), f"CI 90%: {fmt_m(fc['low'])} – {fmt_m(fc['high'])}", "cyan"), unsafe_allow_html=True)
    else:
        c[2].markdown(metric_card("Dự báo 30 ngày tới", "—", "Cần ≥ 10 giao dịch chi tiêu", "cyan"), unsafe_allow_html=True)
    c[3].markdown(metric_card("Doanh thu Affiliate", fmt(ss.revenue), f"Phí giới thiệu {rate(AFFILIATE_RATE * 100)} / giao dịch chuyển", "green"), unsafe_allow_html=True)


# ---------------------------------- Tab 1: Tổng quan ----------------------------------
def bank_card_html(bid: str) -> str:
    b = BANKS[bid]
    tok = ss.api_tokens.get(bid)
    mins = max(int((tok["expires_at"] - datetime.now()).total_seconds() // 60), 0) if tok else 0
    return H(f"""<div class="bankcard" style="--b1:{b['c1']};--b2:{b['c2']}">
        <div class="bc-top">{bank_chip(bid)}<div><div class="bc-name">{b['name']}</div>
        <div class="bc-acc">•••• {MockOpenBankingAPI.account_tail(bid)}</div></div><span class="live">● LIVE</span></div>
        <div class="bc-bal">{fmt(ss.balances[bid])}</div>
        <div class="bc-meta"><span>Không kỳ hạn {rate(b['checking'])}</span><span>Tiết kiệm {rate(b['savings'])}</span></div>
        <div class="bc-tok">🔐 OAuth 2.0 · token còn {mins} phút</div></div>""")


def build_insights(df: pd.DataFrame, fc: dict | None) -> list[tuple[str, str]]:
    now = pd.Timestamp(datetime.now())
    e30 = df[(df["kind"] == "expense") & (df["ts"] >= now - pd.Timedelta(days=30))]
    out: list[tuple[str, str]] = []
    if not e30.empty:
        top = e30.groupby("cat")["spend"].sum().sort_values(ascending=False)
        out.append(("🏆", f"Danh mục chi nhiều nhất: <b>{top.index[0]}</b> - {fmt(top.iloc[0])} ({top.iloc[0] / top.sum() * 100:.0f}% tổng chi 30 ngày)."))
        big = e30.loc[e30["spend"].idxmax()]
        out.append(("💳", f"Giao dịch lớn nhất: <b>{esc(str(big['desc']))}</b> - {fmt(big['spend'])} tại {BANKS[big['bank']]['short']}."))
    if fc:
        verb = {"tăng": "đang <b>tăng</b>", "giảm": "đang <b>giảm</b>", "ổn định": "<b>ổn định</b>"}[fc["trend"]]
        out.append(("📈", f"Chi tiêu 15 ngày gần nhất {verb} ({fc['trend_pct']:+.0f}%) so với 15 ngày trước."))
    n_low = sum(1 for t in ss.txs if t["kind"] != "transfer" and t["conf"] < AI_THRESHOLD and not t.get("reviewed"))
    out.append(("🧠", f"<b>{n_low}</b> giao dịch AI chưa chắc chắn đang chờ bạn xác nhận." if n_low else "AI tự tin với toàn bộ giao dịch (≥ 85%)."))
    return out


def render_overview(df: pd.DataFrame, fc: dict | None) -> None:
    cids = connected_ids()
    cols = st.columns(len(cids))
    for col, bid in zip(cols, cids):
        col.markdown(bank_card_html(bid), unsafe_allow_html=True)
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

    now = pd.Timestamp(datetime.now())
    e30 = df[(df["kind"] == "expense") & (df["ts"] >= now - pd.Timedelta(days=30))]
    left, right = st.columns([1.05, 1])
    with left:
        with kcontainer("glass_donut"):
            st.markdown('<div class="card-title">Cơ cấu chi tiêu <span class="dim">· 30 ngày</span></div>', unsafe_allow_html=True)
            if e30.empty:
                st.caption("Chưa có dữ liệu.")
            else:
                agg = e30.groupby("cat")["spend"].sum().sort_values(ascending=False)
                fig = go.Figure(go.Pie(
                    labels=list(agg.index), values=list(agg.values), hole=0.68, sort=False, textinfo="none",
                    marker=dict(colors=[CAT_META.get(c, CAT_META["Khác"])[1] for c in agg.index], line=dict(color="#0b1020", width=3)),
                    hovertemplate="%{label}<br>%{value:,.0f}đ · %{percent}<extra></extra>"))
                fig.add_annotation(text=f"<b>{fmt_m(agg.sum())}</b><br><span style='font-size:11px;color:#94a3b8'>tổng chi</span>",
                                   showarrow=False, font=dict(size=20, color="#fff", family="Outfit"))
                style_fig(fig, 330)
                fig.update_layout(legend=dict(orientation="v", y=0.5, x=1.0))
                show_plot(fig, "plot_donut")
    with right:
        with kcontainer("glass_bars"):
            st.markdown('<div class="card-title">Chi tiêu theo ngày <span class="dim">· 14 ngày gần nhất</span></div>', unsafe_allow_html=True)
            days = pd.date_range(end=pd.Timestamp(datetime.now().date()), periods=14, freq="D")
            ser = df[df["kind"] == "expense"].groupby("day")["spend"].sum().reindex(days, fill_value=0.0)
            colors = ["rgba(99,102,241,.85)"] * 13 + ["#22d3ee"]
            fig = go.Figure(go.Bar(x=days, y=ser.values / 1e6, marker=dict(color=colors),
                                   hovertemplate="%{x|%d/%m}: %{y:.2f} tr<extra></extra>"))
            fig.add_hline(y=float(ser.mean() / 1e6), line=dict(color="#facc15", dash="dot", width=1.5))
            fig.update_yaxes(title="triệu đ")
            fig.update_xaxes(tickformat="%d/%m")
            show_plot(style_fig(fig, 330, legend=False), "plot_bars")

    l2, r2 = st.columns([1.05, 1])
    with l2:
        with kcontainer("glass_recent"):
            st.markdown('<div class="card-title">Giao dịch gần đây</div>', unsafe_allow_html=True)
            render_tx_list(ss.txs[:6], max_h=420)
    with r2:
        with kcontainer("glass_insight"):
            st.markdown('<div class="card-title">🤖 AI Insights</div>', unsafe_allow_html=True)
            st.markdown("".join(f'<div class="insight"><span>{i}</span><div>{t}</div></div>' for i, t in build_insights(df, fc)), unsafe_allow_html=True)


# ---------------------------------- Tab 2: Giao dịch & AI ----------------------------------
def tx_row_html(t: dict) -> str:
    icon, _ = CAT_META.get(t["cat"], CAT_META["Khác"])
    b = BANKS[t["bank"]]
    conf = float(t["conf"])
    pct = round(conf * 100)
    low = conf < AI_THRESHOLD and not t.get("reviewed")
    if t.get("reviewed"):
        badge, bar = f'<span class="cbadge human">👤 {pct}% · đã xác nhận</span>', "#60a5fa"
    elif low:
        badge, bar = f'<span class="cbadge low">⚠ {pct}% · cần xác nhận</span>', "#facc15"
    else:
        badge, bar = f'<span class="cbadge ok">🤖 {pct}%</span>', "#34d399"
    kind = t["kind"]
    sign = "+" if t["amount"] > 0 else "−"
    cls = "xfer" if kind == "transfer" else "pos" if t["amount"] > 0 else "neg"
    return H(f"""<div class="tx {'warn' if low else ''}"><div class="tx-ic">{icon}</div>
        <div class="tx-main"><div class="tx-desc">{esc(str(t['desc']))}</div>
        <div class="tx-meta"><span class="bmini" style="background:{b['c1']}">{b['short']}</span><span>{esc(t['cat'])}</span>
        <span>· {t['ts']:%d/%m %H:%M}</span>{badge}</div>
        <div class="cbar"><i style="width:{pct}%;background:{bar}"></i></div></div>
        <div class="tx-amt {cls}">{sign}{fmt(abs(t['amount']))}</div></div>""")


def render_tx_list(rows: list[dict], max_h: int = 560) -> None:
    if not rows:
        st.caption("Không có giao dịch phù hợp.")
        return
    st.markdown(f'<div class="txlist" style="max-height:{max_h}px">{"".join(tx_row_html(t) for t in rows)}</div>', unsafe_allow_html=True)


def render_transactions_tab(clf: AIClassifier) -> None:
    h1, h2 = st.columns([3, 1.3], vertical_alignment="center")
    h1.markdown('<div class="card-title" style="font-size:19px">Giao dịch & AI phân loại</div>'
                '<div class="card-sub">TF-IDF + Logistic Regression · Rule-based fallback · Human-in-the-loop (ngưỡng 85%)</div>', unsafe_allow_html=True)
    h2.button("📡  Mô phỏng giao dịch mới", key="tab_sim", type="primary", on_click=simulate_new_transaction, **BTN)

    with st.expander("🧪  AI Playground - thử phân loại một nội dung chuyển khoản"):
        text = st.text_input("Nhập nội dung giao dịch", placeholder="vd: tra tien com trua, ck tien nha t10, grab 123...", key="playground")
        if text.strip():
            p = clf.predict(text, credit=False, memory=ss.corrections)
            icon, color = CAT_META.get(p["cat"], CAT_META["Khác"])
            flag = '<span class="cbadge low">⚠ dưới ngưỡng - sẽ yêu cầu xác nhận</span>' if p["conf"] < AI_THRESHOLD else '<span class="cbadge ok">✓ đủ tin cậy</span>'
            st.markdown(H(f"""<div class="glass" style="display:flex;gap:16px;align-items:center;flex-wrap:wrap"><div style="font-size:34px">{icon}</div>
                <div><div class="bigstat" style="font-size:22px;color:{color}">{p['cat']}</div>
                <div class="card-sub" style="margin:2px 0 0">Nguồn: {p['source']} · chuẩn hoá: <code>{esc(normalize(text))}</code></div></div>
                <div style="margin-left:auto;text-align:right"><div class="bigstat">{round(p['conf'] * 100)}%</div>{flag}</div></div>"""), unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    bank_opts = ["Tất cả"] + [BANKS[b]["name"] for b in connected_ids()]
    cat_opts = ["Tất cả"] + sorted({t["cat"] for t in ss.txs})
    sel_b = f1.selectbox("Ngân hàng", bank_opts, key="flt_bank")
    sel_c = f2.selectbox("Danh mục", cat_opts, key="flt_cat")
    q = f3.text_input("Tìm theo mô tả", placeholder="grab, shopee...", key="flt_q")
    rows = ss.txs
    if sel_b != "Tất cả":
        rows = [t for t in rows if BANKS[t["bank"]]["name"] == sel_b]
    if sel_c != "Tất cả":
        rows = [t for t in rows if t["cat"] == sel_c]
    if q.strip():
        rows = [t for t in rows if q.strip().lower() in str(t["desc"]).lower()]
    n_review = sum(1 for t in rows if t["kind"] != "transfer" and t["conf"] < AI_THRESHOLD and not t.get("reviewed"))
    st.caption(f"Hiển thị {min(len(rows), 60)}/{len(rows)} giao dịch · {n_review} giao dịch cần xác nhận")
    render_tx_list(rows[:60])


# ---------------------------------- Tab 3: Dự báo ----------------------------------
def forecast_chart(fc: dict) -> go.Figure:
    M = 1e6
    S = fc["S"]
    xf = [fc["today"]] + list(fc["dates_f"])
    center = np.concatenate([[S], S + fc["cum"]])
    up = np.concatenate([[S], S + fc["cum"] + fc["margin"]])
    lo = np.concatenate([[S], np.maximum(S + fc["cum"] - fc["margin"], S)])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xf + xf[::-1], y=list(up / M) + list(lo / M)[::-1], fill="toself", fillcolor="rgba(99,102,241,.22)",
                             line=dict(width=0), hoverinfo="skip", name="Khoảng tin cậy 90%"))
    for arr, nm in ((up, "Cận trên 90%"), (lo, "Cận dưới 90%")):
        fig.add_trace(go.Scatter(x=xf, y=arr / M, mode="lines", line=dict(color="rgba(165,180,252,.65)", width=1, dash="dot"),
                                 name=nm, showlegend=False, hovertemplate="%{y:.1f} tr<extra>" + nm + "</extra>"))
    fig.add_trace(go.Scatter(x=list(fc["dates_past"]), y=fc["past_cum"] / M, mode="lines", name="Thực tế 30 ngày qua",
                             line=dict(color="#22d3ee", width=3.5), hovertemplate="%{y:.1f} tr<extra>Thực tế</extra>"))
    fig.add_trace(go.Scatter(x=xf, y=center / M, mode="lines", name="Dự báo (Weighted + Damped Trend)",
                             line=dict(color="#a78bfa", width=3.5, dash="dash"), hovertemplate="%{y:.1f} tr<extra>Dự báo</extra>"))
    fig.add_trace(go.Scatter(x=[xf[-1]], y=[center[-1] / M], mode="markers+text", showlegend=False,
                             marker=dict(size=11, color="#fff", line=dict(color="#a78bfa", width=3)),
                             text=[f"<b>+{fmt_m(fc['total'])}</b>"], textposition="top left", textfont=dict(color="#fff", size=13), hoverinfo="skip"))
    today_s = fc["today"].strftime("%Y-%m-%d")
    fig.add_shape(type="line", x0=today_s, x1=today_s, y0=0, y1=1, yref="paper", line=dict(color="rgba(148,163,184,.55)", width=1.5, dash="dot"))
    fig.add_annotation(x=today_s, y=1.02, yref="paper", text="Hôm nay", showarrow=False, font=dict(color="#94a3b8", size=11))
    fig.update_yaxes(title="Chi tiêu lũy kế (triệu đ)")
    fig.update_xaxes(tickformat="%d/%m")
    fig.update_layout(hovermode="x unified")
    return style_fig(fig, 430)


def render_forecast_tab(fc: dict | None) -> None:
    if not fc:
        st.info("Cần ít nhất 10 giao dịch chi tiêu để AI dự báo. Hãy kết nối thêm ngân hàng hoặc mô phỏng giao dịch mới.")
        return
    c = st.columns(4)
    arrow = {"tăng": "▲", "giảm": "▼", "ổn định": "●"}[fc["trend"]]
    c[0].markdown(metric_card("Dự báo 30 ngày tới", fmt(fc["total"]), f"Trung bình {fmt(fc['total'] / 30)}/ngày", "cyan"), unsafe_allow_html=True)
    c[1].markdown(metric_card("Khoảng tin cậy 90%", f"{fmt_m(fc['low'])} – {fmt_m(fc['high'])}", f"σ ngày = {fmt(fc['sd'])}", "indigo"), unsafe_allow_html=True)
    c[2].markdown(metric_card("Trung bình có trọng số", fmt(fc["base"]) + "/ngày", "Trọng số 3 : 2 : 1", "violet"), unsafe_allow_html=True)
    cls = "up" if fc["trend"] == "tăng" else "down" if fc["trend"] == "giảm" else "flat"
    c[3].markdown(metric_card("Xu hướng chi tiêu", f"{arrow} {fc['trend'].capitalize()}",
                              f'<span class="pill {cls}">{fc["trend_pct"]:+.1f}%</span> chỉ áp dụng 50% (damped)', "amber"), unsafe_allow_html=True)
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    with kcontainer("glass_fc"):
        st.markdown('<div class="card-title">🔮 Dự báo chi tiêu lũy kế 30 ngày tới</div>'
                    '<div class="card-sub">Đường liền: thực tế 30 ngày qua · Đường đứt: dự báo · Dải màu: khoảng tin cậy 90% (mở rộng theo √thời gian)</div>', unsafe_allow_html=True)
        show_plot(forecast_chart(fc), "plot_forecast")
    with kcontainer("glass_fc_detail"):
        st.markdown('<div class="card-title">AI đã tính như thế nào?</div>', unsafe_allow_html=True)
        old_avg = fc["sum_old"] / fc["n_old"] if fc["n_old"] else fc["o"]
        st.markdown(H(f"""<table class="tbl"><tr><th>Cửa sổ thời gian</th><th class="r">Tổng chi</th><th class="r">TB / ngày</th><th class="r">Trọng số</th></tr>
            <tr><td>15 ngày gần nhất</td><td class="r">{fmt(fc['sum_recent'])}</td><td class="r">{fmt(fc['r'])}</td><td class="r g">× 3</td></tr>
            <tr><td>15 ngày trước đó</td><td class="r">{fmt(fc['sum_mid'])}</td><td class="r">{fmt(fc['m'])}</td><td class="r g">× 2</td></tr>
            <tr><td>Cũ hơn ({fc['n_old']} ngày)</td><td class="r">{fmt(fc['sum_old'])}</td><td class="r">{fmt(old_avg)}</td><td class="r g">× 1</td></tr></table>"""),
                    unsafe_allow_html=True)
        st.markdown(H(f"""<div class="formula">Weighted_avg = (3·{fmt(fc['r'])} + 2·{fmt(fc['m'])} + 1·{fmt(fc['o'])}) / 6 = <b>{fmt(fc['base'])}/ngày</b><br>
            Damped trend: hệ số = 1 + 50% × ({fc['ratio']:.2f} − 1), bão hoà dần theo thời gian (φ = 0,92)<br>
            CI 90% = Σ dự báo ± 1,645 · σ · √n  →  <b>{fmt(fc['low'])} – {fmt(fc['high'])}</b></div>"""), unsafe_allow_html=True)


# ---------------------------------- Tab 4: Tối ưu dòng tiền ----------------------------------
def render_cashflow_tab(fc: dict | None, api: MockOpenBankingAPI) -> None:
    cids = connected_ids()
    st.markdown('<div class="card-title" style="font-size:19px">💸 Gợi ý tối ưu dòng tiền</div>'
                '<div class="card-sub">AI chỉ đề xuất chuyển tiền giữa <b>các ngân hàng bạn đã kết nối</b>, sau khi giữ lại khoản dự phòng theo dự báo chi tiêu.</div>', unsafe_allow_html=True)
    lt = ss.last_transfer
    if lt:
        st.markdown(H(f"""<div class="success">✅ <b>Giao dịch thành công</b> · Mã <b>{lt['ref']}</b><br>
            Đã chuyển <b>{fmt(lt['amount'])}</b> từ <b>{BANKS[lt['src']]['name']}</b> sang <b>{BANKS[lt['dst']]['name']}</b> ·
            Lợi nhuận dự kiến <b>+{fmt(lt['gain'])}/năm</b> · Doanh thu Affiliate nền tảng <b>+{fmt(lt['fee'])}</b></div>"""), unsafe_allow_html=True)
    if len(cids) < 2:
        st.warning(f"Bạn đang kết nối {len(cids)}/2 ngân hàng. Cần ít nhất 2 ngân hàng để AI so sánh lãi suất và đề xuất chuyển tiền.")
        return

    plan = build_cashflow_plan(fc, cids)
    c = st.columns(4)
    c[0].markdown(metric_card("Forecast mức cao", fmt(plan["high"]), "Cận trên CI 90%", "cyan"), unsafe_allow_html=True)
    c[1].markdown(metric_card("Buffer an toàn", fmt(plan["buffer"]), "Cộng cố định", "amber"), unsafe_allow_html=True)
    c[2].markdown(metric_card("Reserve động", fmt(plan["reserve"]), "= Forecast cao + Buffer", "indigo"), unsafe_allow_html=True)
    c[3].markdown(metric_card("Doanh thu Affiliate", fmt(ss.revenue), f"{rate(AFFILIATE_RATE * 100)} trên tiền chuyển", "green"), unsafe_allow_html=True)
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

    best = plan["best"]
    with kcontainer("glass_idle"):
        st.markdown(f'<div class="card-title">Phân tích tiền nhàn rỗi <span class="dim">· NH lãi cao nhất: {BANKS[best]["name"]} {rate(BANKS[best]["savings"])}</span></div>', unsafe_allow_html=True)
        trs = "".join(
            f'<tr><td>{bank_chip(r["bank"])} &nbsp;{BANKS[r["bank"]]["name"]}</td><td class="r">{fmt(r["balance"])}</td>'
            f'<td class="r">−{fmt(r["reserve"])}</td><td class="r {"g" if r["idle"] >= 3_000_000 else ""}">{fmt(r["idle"])}</td></tr>'
            for r in plan["rows"])
        st.markdown(H(f"""<table class="tbl"><tr><th>Ngân hàng nguồn</th><th class="r">Số dư</th><th class="r">Reserve phân bổ</th><th class="r">Idle = Số dư − Reserve</th></tr>{trs}</table>"""),
                    unsafe_allow_html=True)

    if not plan["suggestions"]:
        st.success("✨ Dòng tiền của bạn đã được tối ưu - không có khoản tiền nhàn rỗi đáng kể nào cần chuyển.")
    for s in plan["suggestions"]:
        with kcontainer(f"glass_sug_{s['src']}_{s['dst']}"):
            st.markdown(H(f"""<div class="route"><div class="b">{bank_chip(s['src'])}<div><div class="bname">{BANKS[s['src']]['name']}</div>
                <div class="rate">Lãi không kỳ hạn <b>{rate(s['from_rate'])}</b></div></div></div><div class="arrow">➜</div>
                <div class="b">{bank_chip(s['dst'])}<div><div class="bname">{BANKS[s['dst']]['name']}</div>
                <div class="rate">Tiết kiệm online <b>{rate(s['to_rate'])}</b></div></div></div></div>
                <div class="card-sub">Số dư {fmt(s['balance'])} − Reserve {fmt(s['reserve'])} = <b style="color:#34d399">nhàn rỗi {fmt(s['idle'])}</b></div>"""), unsafe_allow_html=True)
            amt = st.slider("Số tiền chuyển (VNĐ)", min_value=1_000_000, max_value=int(s["idle"]), value=int(s["idle"]), step=100_000,
                            format="%d", key=f"amt_{s['id']}_{len(ss.transfers)}")
            gain = amt * (s["to_rate"] - s["from_rate"]) / 100
            fee = amt * AFFILIATE_RATE
            m1, m2, m3 = st.columns(3)
            m1.markdown(f'<div class="card-sub">Lợi nhuận chênh lệch</div><div class="bigstat" style="color:#34d399">+{fmt(gain)}<span class="dim" style="font-size:13px"> /năm</span></div>', unsafe_allow_html=True)
            m2.markdown(f'<div class="card-sub">Tương đương</div><div class="bigstat">+{fmt(gain / 12)}<span class="dim" style="font-size:13px"> /tháng</span></div>', unsafe_allow_html=True)
            m3.markdown(f'<div class="card-sub">Phí Affiliate ({rate(AFFILIATE_RATE * 100)})</div><div class="bigstat" style="color:#a5b4fc">{fmt(fee)}</div>', unsafe_allow_html=True)
            b1, b2 = st.columns([2, 1])
            if b1.button("✅  Chấp nhận chuyển tiền", key=f"acc_{s['id']}_{len(ss.transfers)}", type="primary", **BTN):
                with st.spinner("Đang thực hiện giao dịch..."):
                    ref = api.transfer(s["src"], s["dst"], int(amt))  # time.sleep(2)
                execute_transfer(s, int(amt), ref)
                st.toast(f"Đã chuyển {fmt(amt)} sang {BANKS[s['dst']]['name']} · Affiliate +{fmt(fee)}", icon="💸")
                st.rerun()
            if b2.button("Bỏ qua", key=f"dec_{s['id']}_{len(ss.transfers)}", **BTN):
                ss.dismissed.add(s["id"])
                st.rerun()

    with st.expander("📊  So sánh lãi suất các ngân hàng đã kết nối"):
        trs = "".join(f'<tr><td>{bank_chip(b)} &nbsp;{BANKS[b]["name"]}</td><td class="r">{rate(BANKS[b]["checking"])}</td>'
                      f'<td class="r {"g" if b == best else ""}">{rate(BANKS[b]["savings"])}</td></tr>' for b in cids)
        st.markdown(H(f'<table class="tbl"><tr><th>Ngân hàng</th><th class="r">Không kỳ hạn</th><th class="r">Tiết kiệm online</th></tr>{trs}</table>'), unsafe_allow_html=True)

    if ss.transfers:
        with kcontainer("glass_hist"):
            st.markdown('<div class="card-title">📋 Lịch sử chuyển tiền tối ưu</div>', unsafe_allow_html=True)
            trs = "".join(
                f'<tr><td>{t["ts"]:%d/%m %H:%M}</td><td>{t["ref"]}</td><td>{BANKS[t["src"]]["short"]} ➜ {BANKS[t["dst"]]["short"]}</td>'
                f'<td class="r">{fmt(t["amount"])}</td><td class="r g">+{fmt(t["gain"])}</td><td class="r y">{fmt(t["fee"])}</td></tr>' for t in reversed(ss.transfers))
            st.markdown(H(f"""<table class="tbl"><tr><th>Thời gian</th><th>Mã GD</th><th>Tuyến</th><th class="r">Số tiền</th><th class="r">Lợi nhuận/năm</th><th class="r">Affiliate</th></tr>{trs}</table>"""),
                        unsafe_allow_html=True)


# =====================================================================================
# [9] MAIN
# =====================================================================================
def main() -> None:
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    api = MockOpenBankingAPI()
    clf = get_classifier()

    process_pending(api, clf)   # xử lý OAuth / đồng bộ (spinner) trước khi vẽ giao diện
    render_sidebar()

    if not ss.ekyc_verified:    # CHƯA eKYC -> chỉ hiển thị luồng eKYC
        render_ekyc_page(api)
        return
    if not connected_ids():
        render_empty_state()
        return

    df = get_df()
    fc = compute_forecast(df)
    render_header()
    render_hitl_alerts()
    render_metrics(df, fc)
    st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["📊  Tổng quan", "🧾  Giao dịch & AI", "🔮  Dự báo", "💸  Tối ưu dòng tiền"])
    with t1:
        render_overview(df, fc)
    with t2:
        render_transactions_tab(clf)
    with t3:
        render_forecast_tab(fc)
    with t4:
        render_cashflow_tab(fc, api)


if __name__ == "__main__":
    main()