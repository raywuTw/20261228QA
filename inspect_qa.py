"""Read-only schema viewer for the Supabase QA table."""

import os
import re
from pathlib import Path

import requests
import streamlit as st
from dotenv import dotenv_values


TABLE = "qa_512"
LABELS = {"id": "問答編號", "question": "中文問題", "answer": "客服回答", "embedding": "問題向量"}


def connect():
    config = dotenv_values(Path(__file__).with_name(".env"), encoding="utf-8-sig")
    url = (os.getenv("SUPABASE_URL") or config.get("SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.getenv("SUPABASE_KEY") or config.get("SUPABASE_KEY") or "").strip()
    if not re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co", url) or not key:
        st.error("請檢查 .env 中的 SUPABASE_URL 與 SUPABASE_KEY。網址應為 Supabase 專案的 HTTPS 根網址。")
        st.stop()
    return url + "/rest/v1/", {"apikey": key, "Accept-Profile": "public"}


def load_schema(base, headers):
    try:
        response = requests.get(
            base, headers={**headers, "Accept": "application/openapi+json"},
            timeout=12, allow_redirects=False,
        )
        if response.status_code != 200:
            st.error(f"無法讀取 OpenAPI 結構（HTTP {response.status_code}）。請確認伺服器金鑰及 Data API 設定。")
            st.stop()
        doc = response.json()
        table = doc.get("definitions", {}).get(TABLE) or doc.get("components", {}).get("schemas", {}).get(TABLE)
        if not table or not table.get("properties"):
            st.error("API 未列出 public.qa_512 的欄位。請確認表名、公開的 schema 及目前角色的權限。")
            st.stop()
        return table
    except (requests.RequestException, ValueError):
        st.error("無法取得 Supabase 結構，請確認連線與 Data API 回應後重試。")
        st.stop()


def count_rows(base, headers):
    # HEAD requests return no question text or embedding values.
    try:
        response = requests.head(
            base + TABLE, params={"select": "id", "limit": 1},
            headers={**headers, "Prefer": "count=exact"}, timeout=8, allow_redirects=False,
        )
    except requests.RequestException:
        return None, "筆數查詢未完成，請稍後重新整理。"
    if response.status_code == 403:
        return None, "目前角色沒有讀取資料列的權限（HTTP 403）。仍可檢視欄位結構。"
    total = response.headers.get("Content-Range", "").split("/")[-1]
    if response.status_code in (200, 206) and total.isdigit():
        return int(total), None
    return None, f"無法取得可見筆數（HTTP {response.status_code}）。"


def main():
    st.set_page_config(page_title="qa_512 ｜ 資料表檢視", page_icon="📋", layout="centered")
    st.caption("室內裝修客服   /   Supabase   /   資料表檢視")
    title, refresh = st.columns([3, 1], vertical_alignment="center")
    title.title("public.qa_512")
    refresh.button("重新整理", icon=":material/refresh:", use_container_width=True)
    base, headers = connect()
    with st.spinner("正在讀取 Supabase 結構…"):
        table = load_schema(base, headers)
        count, notice = count_rows(base, headers)

    fields = table["properties"]
    required = set(table.get("required", []))
    rows, keys = [], []
    for name, prop in fields.items():
        pk = "<pk/>" in prop.get("description", "")
        if pk:
            keys.append(name)
        dtype = prop.get("format") or prop.get("type", "未知")
        rows.append({
            "欄位": name, "型別": "integer (int32)" if dtype == "int32" else dtype,
            "主鍵": "是" if pk else "—", "API 必填": "是" if name in required else "否",
            "用途": LABELS.get(name, "—"),
        })
    dim = re.search(r"vector\((\d+)\)", fields.get("embedding", {}).get("format", ""))
    for col, label, value in zip(st.columns(4), ["欄位數", "主鍵", "向量維度", "可見筆數"],
                                 [len(fields), ", ".join(keys) or "未標示", dim[1] if dim else "未知",
                                  count if count is not None else "—"]):
        col.metric(label, value, border=True)
    st.subheader("欄位結構")
    st.table(rows)
    st.caption("欄位、型別、主鍵及必填標記來自 Supabase OpenAPI。用途為專案說明。")
    if notice:
        st.warning(notice)
    with st.expander("在 Supabase SQL Editor 核對筆數與向量維度"):
        st.code("""SELECT count(*) AS total_rows,
       min(vector_dims(embedding)) AS min_dimensions,
       max(vector_dims(embedding)) AS max_dimensions
FROM public.qa_512;""", language="sql")


if __name__ == "__main__":
    main()
