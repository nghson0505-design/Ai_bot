"""
Bot phân tích chart BTC / ETH / SOL bằng AI (Gemini) và gửi về Telegram kèm ảnh chart.
Chạy 1 lần:      python bot.py --once
Chạy định kỳ:    python bot.py
"""
import os
import sys
import time
import base64
import requests
import pandas as pd
import mplfinance as mpf
from dotenv import load_dotenv

load_dotenv()

TG_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TG_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVAL = os.getenv("INTERVAL", "4h")           # 15m, 1h, 4h, 1d ...
RUN_EVERY_MIN = int(os.getenv("RUN_EVERY_MIN", "240"))
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
CANDLES_SHOWN = 100



# ---------- 1. Lấy dữ liệu ----------
def get_klines(symbol: str, interval: str, limit: int = 300) -> pd.DataFrame:
    """Binance bị chặn IP Mỹ (GitHub Actions) nên thử nhiều nguồn theo thứ tự."""
    errors = []
    # 1) Binance mirror dữ liệu công khai, 2) Binance chính, 3) OKX
    for base in ("https://data-api.binance.vision", "https://api.binance.com"):
        try:
            r = requests.get(
                f"{base}/api/v3/klines",
                params={"symbol": symbol, "interval": interval, "limit": limit},
                timeout=15,
            )
            r.raise_for_status()
            cols = ["t", "Open", "High", "Low", "Close", "Volume", "ct", "qv", "n", "tb", "tq", "ig"]
            df = pd.DataFrame(r.json(), columns=cols)
            df["Date"] = pd.to_datetime(df["t"], unit="ms")
            return df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        except Exception as e:
            errors.append(f"{base}: {e}")

    try:
        bar = interval.upper() if interval[-1] in "hd" else interval  # 4h -> 4H, 15m giữ nguyên
        inst = symbol.replace("USDT", "-USDT")
        r = requests.get(
            "https://www.okx.com/api/v5/market/candles",
            params={"instId": inst, "bar": bar, "limit": min(limit, 300)},
            timeout=15,
        )
        r.raise_for_status()
        rows = r.json()["data"][::-1]  # OKX trả mới nhất trước
        df = pd.DataFrame([x[:6] for x in rows], columns=["t", "Open", "High", "Low", "Close", "Volume"])
        df["Date"] = pd.to_datetime(df["t"].astype("int64"), unit="ms")
        return df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    except Exception as e:
        errors.append(f"okx: {e}")
    raise RuntimeError("Không lấy được dữ liệu giá: " + " | ".join(errors))


# ---------- 2. Chỉ báo kỹ thuật ----------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    df["EMA200"] = c.ewm(span=200, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI"] = 100 - 100 / (1 + gain / loss)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

    ma = c.rolling(20).mean()
    sd = c.rolling(20).std()
    df["BB_UP"] = ma + 2 * sd
    df["BB_LOW"] = ma - 2 * sd
    return df


def summarize(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    recent = df.tail(50)
    return {
        "price": round(last["Close"], 2),
        "change_24_candles_pct": round((last["Close"] / df["Close"].iloc[-25] - 1) * 100, 2),
        "ema20": round(last["EMA20"], 2),
        "ema50": round(last["EMA50"], 2),
        "ema200": round(last["EMA200"], 2),
        "rsi14": round(last["RSI"], 1),
        "macd": round(last["MACD"], 3),
        "macd_signal": round(last["MACD_SIGNAL"], 3),
        "macd_hist": round(last["MACD_HIST"], 3),
        "bb_upper": round(last["BB_UP"], 2),
        "bb_lower": round(last["BB_LOW"], 2),
        "support_50": round(recent["Low"].min(), 2),
        "resistance_50": round(recent["High"].max(), 2),
        "volume_vs_avg20": round(last["Volume"] / df["Volume"].tail(20).mean(), 2),
    }


# ---------- 2b. Luật vào lệnh do CODE tính (AI chỉ giải thích) ----------
def daily_trend(symbol: str):
    """Xu hướng khung 1D từ nến đã đóng. Lỗi thì trả None (bot vẫn chạy tiếp)."""
    try:
        d = get_klines(symbol, "1d", 300).iloc[:-1]
        c = d["Close"]
        ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        ema200 = float(c.ewm(span=200, adjust=False).mean().iloc[-1])
        close = float(c.iloc[-1])
        if close > ema200 and ema50 > ema200:
            side = "UP"
        elif close < ema200 and ema50 < ema200:
            side = "DOWN"
        else:
            side = "NGANG"
        return {"side": side, "close": round(close, 2),
                "ema50": round(ema50, 2), "ema200": round(ema200, 2)}
    except Exception as e:
        print(f"[CẢNH BÁO] {symbol}: không lấy được khung 1D: {e}")
        return None


def make_plan(df: pd.DataFrame, trend) -> dict:
    """Đánh theo xu hướng: 1D xác định hướng, 4H chờ hồi về EMA50 + RSI quay lại."""
    c, h, l = df["Close"], df["High"], df["Low"]
    prev_c = c.shift()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
    entry = float(c.iloc[-1])
    ema50 = float(df["EMA50"].iloc[-1])
    rsi_now, rsi_prev = float(df["RSI"].iloc[-1]), float(df["RSI"].iloc[-2])
    recent = df.tail(5)

    plan = {"tin_hieu": "KHONG THAM GIA", "xu_huong_1D": trend["side"] if trend else "KHONG RO",
            "atr14": round(atr, 2), "ly_do": ""}
    if not trend:
        plan["ly_do"] = "Không lấy được dữ liệu khung 1D"
        return plan
    if trend["side"] == "NGANG":
        plan["ly_do"] = "Xu hướng 1D chưa rõ (giá/EMA50/EMA200 không cùng chiều)"
        return plan

    if trend["side"] == "UP":
        side = "LONG"
        conds = [
            ("giá hồi về sát EMA50 (4H)", recent["Low"].min() <= ema50 + 0.5 * atr),
            ("nến đóng cửa trên EMA50", entry > ema50),
            ("RSI trước đó trong 40-50", 40 <= rsi_prev <= 50),
            ("RSI quay lên", rsi_now > rsi_prev),
        ]
    else:
        side = "SHORT"
        conds = [
            ("giá hồi lên sát EMA50 (4H)", recent["High"].max() >= ema50 - 0.5 * atr),
            ("nến đóng cửa dưới EMA50", entry < ema50),
            ("RSI trước đó trong 50-60", 50 <= rsi_prev <= 60),
            ("RSI quay xuống", rsi_now < rsi_prev),
        ]

    missing = [name for name, ok in conds if not ok]
    if missing:
        plan["ly_do"] = f"Xu hướng 1D {trend['side']} nhưng chưa đủ điều kiện: " + "; ".join(missing)
        return plan

    risk = 1.5 * atr
    sign = 1 if side == "LONG" else -1
    plan.update({
        "tin_hieu": side,
        "vao_lenh": round(entry, 2),
        "cat_lo": round(entry - sign * risk, 2),
        "chot_loi_1": round(entry + sign * risk, 2),       # RR 1:1
        "chot_loi_2": round(entry + sign * 2 * risk, 2),   # RR 1:2
        "vi_the_pct_von": round(1 / (risk / entry), 1),    # nếu rủi ro 1% vốn/lệnh
        "ly_do": "Đủ điều kiện: 1D cùng hướng, hồi về EMA50, RSI quay lại",
    })
    return plan


def plan_text(plan: dict) -> str:
    if plan["tin_hieu"] == "KHONG THAM GIA":
        return (f"🔎 Kế hoạch (do code tính): KHÔNG THAM GIA\n"
                f"Xu hướng 1D: {plan['xu_huong_1D']} | ATR14: {plan['atr14']}\n"
                f"Lý do: {plan['ly_do']}")
    icon = "🟢" if plan["tin_hieu"] == "LONG" else "🔴"
    return (f"{icon} Kế hoạch (do code tính): {plan['tin_hieu']}\n"
            f"Vào lệnh: {plan['vao_lenh']} | Cắt lỗ: {plan['cat_lo']}\n"
            f"Chốt lời 1 (1R): {plan['chot_loi_1']} | Chốt lời 2 (2R): {plan['chot_loi_2']}\n"
            f"Nếu rủi ro 1% vốn/lệnh: vị thế khoảng {plan['vi_the_pct_von']}% vốn (trên 100% là cần đòn bẩy)\n"
            f"ATR14: {plan['atr14']} | Cắt lỗ = 1.5 x ATR")


# ---------- 3. Vẽ chart ----------
def draw_chart(df: pd.DataFrame, symbol: str, info: dict, path: str):
    d = df.tail(CANDLES_SHOWN)
    ap = [
        mpf.make_addplot(d["EMA20"], color="#f5c518", width=1),
        mpf.make_addplot(d["EMA50"], color="#00bfff", width=1),
        mpf.make_addplot(d["EMA200"], color="#ff66cc", width=1),
        mpf.make_addplot(d["BB_UP"], color="gray", linestyle="--", width=0.7),
        mpf.make_addplot(d["BB_LOW"], color="gray", linestyle="--", width=0.7),
        mpf.make_addplot(d["RSI"], panel=2, color="#b388ff", ylabel="RSI"),
        mpf.make_addplot([70] * len(d), panel=2, color="red", linestyle=":", width=0.6),
        mpf.make_addplot([30] * len(d), panel=2, color="green", linestyle=":", width=0.6),
        mpf.make_addplot(d["MACD"], panel=3, color="#00bfff", ylabel="MACD"),
        mpf.make_addplot(d["MACD_SIGNAL"], panel=3, color="orange"),
        mpf.make_addplot(d["MACD_HIST"], panel=3, type="bar", color="gray", alpha=0.5),
    ]
    mpf.plot(
        d,
        type="candle",
        style="nightclouds",
        addplot=ap,
        volume=True,
        volume_panel=1,
        panel_ratios=(6, 2, 2, 2),
        hlines=dict(
            hlines=[info["support_50"], info["resistance_50"]],
            colors=["#00e676", "#ff5252"],
            linestyle="--",
            linewidths=1,
        ),
        title=f"\n{symbol} - {INTERVAL} | EMA20 (vang) EMA50 (xanh) EMA200 (hong) | "
              f"S:{info['support_50']} R:{info['resistance_50']}",
        figsize=(12, 9),
        savefig=dict(fname=path, dpi=110),
    )


# ---------- 4. Phân tích bằng AI ----------
API = "https://generativelanguage.googleapis.com/v1beta"
BAD_WORDS = ("image", "tts", "live", "audio", "embedding", "robotics", "computer", "learnlm",
             "omni", "preview", "exp", "thinking")
_working_model = None
_ai_dead = False
_ai_dead_reason = ""


def _headers():
    return {"x-goog-api-key": GEMINI_KEY, "Content-Type": "application/json"}


def discover_models() -> list:
    """Hỏi Google xem key này dùng được model flash nào (tránh lỗi sai tên model)."""
    try:
        r = requests.get(f"{API}/models", params={"pageSize": 200}, headers=_headers(), timeout=20)
        r.raise_for_status()
    except Exception as e:
        print(f"[AI] Không lấy được danh sách model: {e}")
        return []
    names = []
    for m in r.json().get("models", []):
        n = m.get("name", "").replace("models/", "")
        if "generateContent" not in m.get("supportedGenerationMethods", []):
            continue
        if "flash" not in n or any(w in n for w in BAD_WORDS):
            continue
        names.append(n)
    names.sort(reverse=True)                      # bản mới trước
    names.sort(key=lambda n: "lite" in n)         # bản lite xếp sau
    return names


def call_gemini(model: str, prompt: str, b64: str, with_image: bool = True,
                use_thinking: bool = True) -> str:
    parts = []
    if with_image:
        parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
    parts.append({"text": prompt})
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {"maxOutputTokens": 4000, "temperature": 0.4},
    }
    if use_thinking:
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "low"}

    for attempt in range(3):
        r = requests.post(f"{API}/models/{model}:generateContent",
                          headers=_headers(), json=body,
                          timeout=60 if with_image else 40)
        if r.status_code == 503 and attempt < 2:      # model quá tải tạm thời -> chờ rồi thử lại
            time.sleep(15 * (attempt + 1))
            continue
        if r.status_code == 400 and use_thinking and "thinking" in r.text.lower():
            return call_gemini(model, prompt, b64, with_image, use_thinking=False)
        if not r.ok:                                    # 429 (hết quota) / 404 ... -> sang model khác
            raise RuntimeError(f"{r.status_code}: {r.text[:200]}")
        out = r.json()["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in out if not p.get("thought")).strip()
        if not text:
            raise RuntimeError("trả về rỗng")
        return text
    raise RuntimeError("quá tải 503 sau 3 lần thử")


def ai_analyze(symbol: str, info: dict, image_path: str) -> str:
    global _working_model, _ai_dead, _ai_dead_reason
    if _ai_dead:
        raise RuntimeError(_ai_dead_reason)

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    prompt_img = f"""Bạn là chuyên gia phân tích kỹ thuật crypto. Hãy phân tích {symbol} khung {INTERVAL}
dựa trên ảnh chart đính kèm và số liệu chỉ báo sau:
{info}

Mục ke_hoach trong số liệu là kế hoạch do hệ thống tính sẵn. Bạn chỉ giải thích, KHÔNG tự nghĩ ra
mức vào lệnh, cắt lỗ, chốt lời mới; chỉ được nhắc các mức có trong ke_hoach. Nếu tin_hieu là
KHONG THAM GIA thì nói rõ nên đứng ngoài và nêu lý do.

Trả lời bằng tiếng Việt, ngắn gọn (tối đa ~900 ký tự), không dùng markdown, theo format:
Xu hướng: ...
Hỗ trợ / Kháng cự: ...
Tín hiệu (RSI, MACD, EMA, Volume): ...
Kịch bản tăng: ...
Kịch bản giảm: ...
Nhận định: TĂNG / GIẢM / ĐI NGANG (kèm mức độ tự tin %)
Lưu ý: đây không phải lời khuyên đầu tư."""
    prompt_txt = prompt_img.replace("dựa trên ảnh chart đính kèm và số liệu chỉ báo sau",
                                    "dựa trên số liệu chỉ báo sau")

    if _working_model:
        candidates = [_working_model]
    else:
        candidates = [MODEL, "gemini-flash-latest"]
        for n in discover_models():
            if n not in candidates:
                candidates.append(n)
        candidates = candidates[:4]
        print(f"[AI] Model sẽ thử: {candidates}")

    errors = []
    for model in candidates:
        for with_image in (True, False):
            try:
                text = call_gemini(model, prompt_img if with_image else prompt_txt, b64, with_image)
                _working_model = model
                print(f"[AI] Dùng model {model} ({'có ảnh' if with_image else 'chỉ số liệu'})")
                return text
            except requests.exceptions.Timeout:
                errors.append(f"{model}: timeout ({'có ảnh' if with_image else 'không ảnh'})")
                print(f"[AI] {model} timeout" + (", thử lại không kèm ảnh" if with_image else ""))
                continue                      # timeout có ảnh -> thử lại chỉ với số liệu
            except Exception as e:
                errors.append(f"{model}: {e}")
                print(f"[AI] {model} lỗi: {e}")
                break                         # lỗi khác -> sang model tiếp theo
    reason = " | ".join(errors)
    if not _working_model:
        _ai_dead = True
        _ai_dead_reason = reason
    raise RuntimeError(reason)


def rule_based(info: dict) -> str:
    """Nhận định theo luật, dùng khi AI lỗi để vẫn có tin gửi về Telegram."""
    p = info["price"]
    score = 0
    score += 1 if p > info["ema50"] else -1
    score += 1 if p > info["ema200"] else -1
    score += 1 if info["macd_hist"] > 0 else -1
    if info["rsi14"] > 70:
        rsi_note, score = "quá mua", score - 1
    elif info["rsi14"] < 30:
        rsi_note, score = "quá bán", score + 1
    else:
        rsi_note = "trung tính"
    bias = "TĂNG" if score >= 2 else "GIẢM" if score <= -2 else "ĐI NGANG"
    return (
        "(AI tạm thời lỗi - nhận định theo chỉ báo)\n"
        f"Giá: {p} | EMA20: {info['ema20']} | EMA50: {info['ema50']} | EMA200: {info['ema200']}\n"
        f"RSI14: {info['rsi14']} ({rsi_note}) | MACD hist: {info['macd_hist']}\n"
        f"Hỗ trợ: {info['support_50']} | Kháng cự: {info['resistance_50']}\n"
        f"Nghiêng về: {bias}\n"
        "Lưu ý: đây không phải lời khuyên đầu tư."
    )


# ---------- 5. Gửi Telegram ----------
def send_telegram(image_path: str, caption: str, text: str):
    base = f"https://api.telegram.org/bot{TG_TOKEN}"
    with open(image_path, "rb") as f:
        r = requests.post(
            f"{base}/sendPhoto",
            data={"chat_id": TG_CHAT_ID, "caption": caption[:1000]},
            files={"photo": f},
            timeout=60,
        )
    r.raise_for_status()
    r = requests.post(
        f"{base}/sendMessage",
        data={"chat_id": TG_CHAT_ID, "text": text[:4000]},
        timeout=30,
    )
    r.raise_for_status()


# ---------- Main ----------
def run_once():
    failed = False
    for symbol in SYMBOLS:
        try:
            df = add_indicators(get_klines(symbol, INTERVAL).iloc[:-1])  # bỏ nến chưa đóng
            info = summarize(df)
            plan = make_plan(df, daily_trend(symbol))
            info["ke_hoach"] = plan
            path = f"/tmp/{symbol}_{INTERVAL}.png" if os.name != "nt" else f"{symbol}_{INTERVAL}.png"
            draw_chart(df, symbol, info, path)
            try:
                analysis = ai_analyze(symbol, info, path)
            except Exception as e:
                print(f"[CẢNH BÁO] {symbol}: AI lỗi, dùng nhận định theo chỉ báo: {e}")
                analysis = rule_based(info) + f"\n\nLý do AI lỗi: {str(e)[:700]}"
            caption = f"{symbol} ({INTERVAL}) - Giá: {info['price']} | RSI: {info['rsi14']}"
            send_telegram(path, caption, f"📊 {symbol}\n\n{plan_text(plan)}\n\n{analysis}")
            print(f"[OK] {symbol}")
        except Exception as e:
            failed = True
            print(f"[LỖI] {symbol}: {e}")
        time.sleep(2)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    if "--once" in sys.argv:
        run_once()
    else:
        while True:
            run_once()
            print(f"Ngủ {RUN_EVERY_MIN} phút...")
            time.sleep(RUN_EVERY_MIN * 60)
