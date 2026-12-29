"""室內裝修問答客服。僅使用 Supabase 的 public.qa_512 題庫。"""

import json
import logging
import os
import re
from base64 import b64encode
from html import escape
from pathlib import Path

import numpy as np
import requests
import streamlit as st
from dotenv import dotenv_values
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parent
MODEL = "BAAI/bge-small-zh-v1.5"
DIM = 512
MIN_SIMILARITY = 0.69
SUGGESTIONS = [
    ("calculate", "裝修費用怎麼算？"),
    ("schedule", "裝修需要多久？"),
    ("layers", "木地板有哪些？"),
    ("local_shipping", "廢棄物誰清運？"),
]


class DatabaseError(Exception):
    """只向頁面提供不含金鑰或原始回應的錯誤訊息。"""


def cloud_rows(url, key):
    # 僅在伺服器端讀取題庫，不傳送使用者問題，也不把金鑰送到瀏覽器。
    if not re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co", url):
        raise DatabaseError("請確認 SUPABASE_URL 為 Supabase 專案的 HTTPS 根網址。")
    offset = 0
    while True:
        response = requests.get(
            url + "/rest/v1/qa_512",
            headers={"apikey": key, "Prefer": "count=exact"},
            params={"select": "id,question,answer,embedding", "order": "id.asc",
                    "limit": 300, "offset": offset},
            timeout=(3, 8), allow_redirects=False,
        )
        response.raise_for_status()
        rows = response.json()
        if not rows:
            raise DatabaseError("Supabase 沒有可讀取的問答。請確認 qa_512 的資料與讀取權限。")
        for row in rows:
            vector = row["embedding"]
            if isinstance(vector, str):
                vector = json.loads(vector)
            yield row["id"], row["question"], row["answer"], vector
        offset += len(rows)
        total = int(response.headers["Content-Range"].split("/")[-1])
        if offset >= total:
            break


def make_index(rows):
    records, vectors = [], []
    for item_id, question, answer, vector in rows:
        if not question.strip() or not answer.strip():
            raise ValueError("Blank QA")
        records.append((int(item_id), question, answer))
        vectors.append(vector)
    matrix = np.asarray(vectors, dtype=np.float32)
    if not records or matrix.shape != (len(records), DIM) or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid vector length")
    return records, matrix / norms


@st.cache_resource(ttl=300, show_spinner=False)
def load_supabase_index():
    """只快取成功載入的雲端題庫。連線失敗時允許立即重試。"""
    config = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    url = (os.getenv("SUPABASE_URL") or config.get("SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.getenv("SUPABASE_KEY") or config.get("SUPABASE_KEY") or "").strip()
    if not url or not key:
        raise DatabaseError("請在伺服器設定 SUPABASE_URL 和 SUPABASE_KEY。")
    try:
        return make_index(cloud_rows(url, key))
    except requests.HTTPError as err:
        status = err.response.status_code
        if status == 403:
            raise DatabaseError("Supabase 拒絕讀取 qa_512（HTTP 403）。請確認資料表與向量欄位的讀取權限。") from None
        raise DatabaseError(f"Supabase 查詢失敗（HTTP {status}）。請確認連線設定與資料表。") from None
    except requests.exceptions.JSONDecodeError:
        raise DatabaseError("Supabase 回傳的資料格式無法解析。") from None
    except requests.RequestException:
        raise DatabaseError("目前無法連線至 Supabase，請稍後再試。") from None
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        raise DatabaseError("題庫格式不符。請確認問答欄位及 512 維向量是否完整。") from None


@st.cache_resource(show_spinner=False)
def get_model():
    return TextEmbedding(model_name=MODEL, threads=4)


def search(question, records, matrix):
    # 先以同一個 BGE 模型轉成 512 維，再正規化。兩個單位向量的內積就是餘弦相似度。
    vector = np.asarray(next(get_model().embed([question])), dtype=np.float32)
    norm = np.linalg.norm(vector)
    if vector.shape != (DIM,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid query vector")
    scores = matrix @ (vector / norm)
    return [records[i] for i in np.argsort(-scores)[:3] if scores[i] >= MIN_SIMILARITY]


def artwork(svg, name="", color="#387462"):
    """只將程式內的靜態圖稿轉成圖片，避免 HTML 清理器移除 SVG。"""
    svg = svg.strip().replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    data = b64encode(svg.replace("currentColor", color).encode()).decode("ascii")
    return f'<img alt="" class="{name}" src="data:image/svg+xml;base64,{data}">'


# 內嵌的客廳插畫不需要外部圖片或字型服務。
ROOM = """
<svg viewBox="0 0 360 194" class="room" aria-hidden="true">
 <defs>
  <linearGradient id="wall" x2="0" y2="1"><stop stop-color="#efc696"/><stop offset="1" stop-color="#f8e7cd"/></linearGradient>
 </defs>
 <path fill="url(#wall)" d="M87 178V99a97 97 0 0 1 194 0v79"/>
 <path fill="#ffefd8" opacity=".74" d="M242 21l-98 157h33l84-135zm23 30l-76 127h16l68-107z"/>
 <ellipse fill="#c4d6c9" cx="179" cy="177" rx="166" ry="10"/>
 <ellipse fill="#fff7e7" cx="184" cy="179" rx="100" ry="9"/>
 <path d="M276 1v41" stroke="#664935" stroke-width="2"/>
 <circle cx="276" cy="56" r="9" fill="#fff6d6"/>
 <path d="M250 56a26 22 0 0 1 52 0" fill="#bc6946"/><rect x="271" y="32" width="10" height="7" rx="3" fill="#845032"/>
 <rect x="139" y="24" width="56" height="61" rx="2" fill="#98623e"/>
 <path d="M142 27h50v55h-50z" fill="#fff9eb"/>
 <circle cx="174" cy="47" r="10" fill="#e7a058"/>
 <path d="M148 76V56q19-10 38 11v9" fill="#88aba0"/><path d="M148 76q17-20 38-20v20" fill="#376f63"/>
 <g fill="none" stroke="#356758" stroke-width="2.5"><path d="M51 148Q52 83 28 62M51 149Q43 98 77 77M50 119L22 99M52 111L54 55M53 133L76 113"/></g>
 <g fill="#498674"><path d="M39 83Q13 83 15 48Q43 51 39 83M55 74Q34 52 57 31Q71 54 55 74M35 111Q8 113 3 89Q27 84 35 111"/></g>
 <g fill="#78a381"><path d="M60 96Q64 59 92 64Q88 91 60 96M58 129Q64 99 89 105Q83 126 58 129"/></g>
 <path d="M32 135h39l-5 35q-13 7-29 0" fill="#c87350"/><rect x="29" y="131" width="45" height="9" rx="3" fill="#df926a"/>
 <path d="M95 155l-4 21m157-21 4 21" stroke="#684b37" stroke-width="7"/>
 <rect x="85" y="94" width="170" height="65" rx="18" fill="#256355"/>
 <rect x="91" y="93" width="77" height="47" rx="12" fill="#579787"/><rect x="170" y="93" width="78" height="47" rx="12" fill="#4e8e7e"/>
 <rect x="78" y="133" width="185" height="30" rx="9" fill="#216453"/>
 <rect x="91" y="131" width="160" height="16" rx="8" fill="#76aa96"/>
 <rect x="76" y="119" width="22" height="44" rx="10" fill="#39816d"/><rect x="242" y="119" width="22" height="44" rx="10" fill="#39816d"/>
 <g transform="rotate(-13 120 118)"><rect x="105" y="101" width="31" height="31" rx="6" fill="#ffe9bb"/><path d="M111 102v29m7-29v29m7-29v29m7-29v29" stroke="#eab877" stroke-width="2"/></g>
 <rect x="204" y="100" width="31" height="31" rx="6" fill="#e58a5d" transform="rotate(12 220 115)"/>
 <path d="M154 158l-6 24m60-24 6 24m-33-24v18" stroke="#7a5036" stroke-width="5"/>
 <rect x="137" y="152" width="88" height="9" rx="4" fill="#ac6d46"/><ellipse cx="181" cy="152" rx="44" ry="5" fill="#edbd86"/>
 <path d="M168 151h27m-25-4h26" stroke="#b2603c" stroke-width="3"/>
 <path d="M289 141l-5 34m31-34 6 34" stroke="#8a593d" stroke-width="4"/>
 <rect x="275" y="136" width="56" height="7" rx="3" fill="#be8153"/>
 <path d="M301 113v-17m0 22-13-15m13 7 12-19" stroke="#377461" stroke-width="2"/>
 <g fill="#639576"><ellipse cx="288" cy="101" rx="7" ry="4"/><ellipse cx="301" cy="94" rx="4" ry="8"/><ellipse cx="313" cy="94" rx="6" ry="4"/></g>
 <path d="M294 112h14q-3 6 3 11t-3 13h-14q-9-8-3-13t3-11" fill="#fdf9ea"/>
</svg>"""

HOME = artwork('''<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round">
        <path d="M2 11L12 3l10 8M5 9v12h5v-7h4v7h5V9"/></svg>''', color="#387462")

ROBOT = artwork('''<svg width="26" height="26" viewBox="0 0 26 26" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M13 3v4M5 13H2v5h3m16-5h3v5h-3"/>
                <rect x="5" y="7" width="16" height="15" rx="5"/>
                <path d="M10 13v1m6-1v1m-5 3q2 2 4 0"/>
              </svg>''', color="#ffffff")

INFO = artwork('''<svg width="18" height="18" viewBox="0 0 20 20" stroke="currentColor" fill="none" stroke-width="1.6">
      <circle cx="10" cy="10" r="8"/><path d="M10 9v5m0-9v2"/></svg>''', color="#536a63")

STYLE = """
<style>
header[data-testid="stHeader"] {display:none}
.stApp {background:#f5f6f1;color:#183e37;font-family:"Microsoft JhengHei",sans-serif;}
.stMainBlockContainer {max-width:990px;padding:clamp(18px,4vh,50px) 32px 28px;}
.hero {position:relative;isolation:isolate;overflow:hidden;background:linear-gradient(108deg,#e0eee4,#e6efe3 62%,#f7eedc);
 border:1px solid #dfe8dd;border-radius:24px;padding:35px 40px;min-height:204px;}
.hero .eyebrow {font-size:14px;letter-spacing:.12em;font-weight:700;color:#387462;display:flex;align-items:center;gap:9px}
.hero h1 {color:#103e34;font:bold clamp(30px,4vw,43px)/1.35 "Microsoft JhengHei",sans-serif;margin:0;padding:10px 0 7px;letter-spacing:.025em}
.hero p {color:#426258;font-size:16px;margin:0;max-width:57%}
.hero .room {position:absolute;right:2%;bottom:4%;width:39%;z-index:-1}
.st-key-panel {background:white;border:1px solid #dee6df;border-radius:24px;padding:22px 30px 26px;box-shadow:0 8px 30px #324e3909}
.agent {display:flex;gap:12px;align-items:center;font-weight:700;font-size:17px;color:#183e37}
.avatar {display:grid;place-items:center;border-radius:14px;background:#1d6656;color:#fff;height:44px;width:44px;flex:none}
.source {font-size:13px;color:#577369;font-weight:400;margin-top:2px}
.st-key-toolbar {border-bottom:1px solid #e8eeea;padding-bottom:16px}
.st-key-clear button {background:transparent;border:0;color:#55736b}
.st-key-clear button:hover {background:#f0f6f3;color:#195649}
.st-key-history {padding:4px 0;scrollbar-width:thin;}
.turn {display:flex;flex-direction:column;gap:16px;color:#203e36;font-size:16px;line-height:1.8;overflow-wrap:anywhere;padding:4px 6px 4px 0}
.bubble {white-space:pre-wrap;max-width:88%;padding:14px 19px;border-radius:18px;align-self:flex-start;background:#eef5f0;border-top-left-radius:4px}
.mine {background:#206858;color:white;align-self:flex-end;border-radius:18px 4px 18px 18px}
.matched {font-weight:700;font-size:17px;display:block;margin-bottom:6px;color:#174f40}
.related {max-width:92%;margin-top:-5px;font-size:15px}
.related summary {color:#226958;cursor:pointer;font-weight:600}
.related article {padding:10px 0;white-space:pre-wrap;border-bottom:1px solid #dde8e1}
.st-key-examples button {border-radius:20px;background:#fff;border:1px solid #c6dcd2;color:#226454;padding:6px 12px}
.st-key-examples button:hover,.st-key-examples button:focus {background:#eaf6ee;color:#144539;border-color:#60a08c}
.st-key-examples button p {font-size:14px}
.st-key-compose {border-top:1px solid #e8eeea;padding-top:18px}
.st-key-compose [data-testid="stTextInputRootElement"] {background:#f7f9f7;border-radius:14px;border:1px solid #d2dfd8;min-height:51px}
.st-key-compose [data-testid="stTextInputRootElement"]:focus-within {border-color:#29705e;box-shadow:0 0 0 3px #d8ede5}
.st-key-compose input {color:#183e37;-webkit-text-fill-color:#183e37;caret-color:#183e37;padding-left:16px}
.st-key-compose input::placeholder {-webkit-text-fill-color:#6c817a;opacity:1}
.st-key-compose button {color:white;background:#196350;border:1px solid #196350;border-radius:14px;min-height:51px;font-weight:bold}
.st-key-compose button:hover {background:#114b3c;color:white;border-color:#114b3c}
.note {color:#536a63;font-size:14px;line-height:1.8;display:flex;gap:10px;align-items:flex-start;padding:3px 8px}
.note img {flex:none;margin-top:3px}
.note b {margin-right:10px;color:#36584f}
@media(max-width:720px){
 .stMainBlockContainer {padding:14px 12px 24px}
 .hero {padding:21px 18px;min-height:160px;border-radius:18px}
 .hero .room {width:36%;right:0;bottom:5%}
 .hero p {font-size:14px;max-width:62%}
 .hero h1 {font-size:clamp(23px,6vw,30px)}
 .st-key-panel {padding:15px 14px 18px;border-radius:18px}
 .bubble {max-width:96%;padding:12px;font-size:15px}
 .st-key-compose button {padding:6px 10px}
 .st-key-compose button p,.st-key-clear button p {font-size:14px}
 .agent {font-size:15px;gap:7px}.avatar {width:36px;height:36px}
 .source {font-size:12px}.note {font-size:13px}
 .st-key-examples button {padding:5px 9px}
 .st-key-examples button p {font-size:13px}
}
@media(max-width:490px){
 .st-key-examples {display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .st-key-examples .stElementContainer,.st-key-examples button {width:100%}
 .st-key-examples button {padding:6px 2px}
 .st-key-compose button [data-testid="stIconMaterial"], .st-key-clear button [data-testid="stIconMaterial"] {display:none}
 .st-key-compose input {padding-left:10px}
}
@media(max-width:360px){
 .st-key-examples button [data-testid="stIconMaterial"] {display:none}
 .st-key-toolbar {flex-wrap:nowrap}
 .st-key-clear button {padding-inline:3px}
}
</style>"""


def render_turn(question, results):
    # 使用者及題庫文字都先跳脫，避免把輸入內容當成網頁標籤執行。
    html = f'<div class="turn"><div class="bubble mine">{escape(question)}</div>'
    if not results:
        html += ('<div class="bubble">目前找不到夠接近的裝修問答。請試著補充空間、材料或想解決的問題，'
                 '例如「浴室磁磚怎麼選？」</div>')
    else:
        _, title, answer = results[0]
        html += (f'<div class="bubble"><span class="matched">{escape(title)}</span>'
                 f'{escape(answer)}</div>')
        if len(results) > 1:
            html += f'<details class="related"><summary>查看其他相關問答（{len(results)-1}）</summary>'
            for _, title, answer in results[1:]:
                html += f'<article><b>{escape(title)}</b><br>{escape(answer)}</article>'
            html += '</details>'
    st.html(html + '</div>')


def main():
    st.set_page_config(page_title="AI 線上客服系統｜室內裝修", page_icon="🏠", layout="wide")
    st.html(STYLE)
    st.html(f"""
    <div class="hero">
      <div class="eyebrow">
       {HOME}室內裝修諮詢
      </div>
      <h1>AI 線上客服系統</h1>
      <p>選材、預算、工期和清運，裝修問題都可以問。</p>
      {artwork(ROOM, "room")}
    </div>""")
    try:
        with st.spinner("正在連接裝修題庫…"):
            records, matrix = load_supabase_index()
    except (DatabaseError, OSError, UnicodeError) as err:
        st.error(str(err) if isinstance(err, DatabaseError) else "無法讀取伺服器連線設定。")
        # 按鈕觸發 Streamlit 重跑，重新連線成功後才顯示查詢表單。
        st.button("重新連線", icon=":material/refresh:")
        st.stop()

    # 對話只存於目前的 Streamlit 工作階段，不與其他訪客共用。
    history = st.session_state.setdefault("supabase_history", [])
    with st.container(key="panel", gap="small"):
        with st.container(key="toolbar", horizontal=True, vertical_alignment="center"):
            st.html(f"""
            <div class="agent"><span class="avatar">
              {ROBOT}</span>
              <div>裝修小幫手<div class="source">Supabase · {len(records)} 筆問答</div></div>
            </div>""")
            if st.button("清除對話", key="clear", icon=":material/restart_alt:"):
                history.clear()
                st.session_state.pop("query", None)
        # 先保留對話位置，處理下方表單後再一次繪製最新對話。
        chat_slot = st.empty()
        selected = None
        if not history:
            with st.container(key="examples", horizontal=True, gap="xsmall"):
                for icon, example in SUGGESTIONS:
                    if st.button(example, icon=f":material/{icon}:", key=f"ask_{icon}"):
                        selected = example

        with st.form("question_form", clear_on_submit=True, border=False):
            with st.container(key="compose", horizontal=True, vertical_alignment="center", gap="small"):
                text = st.text_input("裝修問題", key="query", label_visibility="collapsed",
                                     placeholder="輸入你的裝修問題…", autocomplete="off")
                submitted = st.form_submit_button("送出查詢", icon=":material/send:",
                                                  icon_position="right", type="primary")
        if submitted or selected:
            question = (selected or text).strip()
            if not question:
                st.warning("請先輸入想查詢的裝修問題。")
            elif len(question) > 300:
                st.warning("請將問題縮短到 300 字以內，並一次詢問一個主題。")
            else:
                try:
                    with st.spinner("正在比對相似的裝修問題…"):
                        matches = search(question, records, matrix)
                except Exception as err:
                    logging.error("Embedding failed: %s", type(err).__name__)
                    st.error("目前無法載入模型或完成查詢。首次使用需連網下載模型，請確認網路後再試。")
                else:
                    history.append((question, matches))
                    del history[:-20]
                    # 首次成功查詢後收起快捷按鈕，讓出更多閱讀空間。
                    if len(history) == 1:
                        st.rerun()
        with chat_slot.container():
            with st.container(key="history", height=360 if history else "content",
                              border=False, autoscroll=True if history else None):
                if not history:
                    st.html('<div class="turn"><div class="bubble">你好！我是裝修小幫手。<br>'
                            '你想了解哪個裝修問題？可以直接提問，或點選下方常見問題。</div></div>')
                for question, results in history:
                    render_turn(question, results)

    st.html(f"""<div class="note">
      {INFO}
      <div><b>使用提醒</b>此模型僅供教學展示。回答取自裝修問答集xxxxxxxxxxxxxxx，實際費用與工期請以現場評估及正式報價為準。</div>
    </div>""")


if __name__ == "__main__":
    main()
