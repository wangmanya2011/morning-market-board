import os
import json
import re
from datetime import datetime, timezone, timedelta
import requests
import yfinance as yf


def fetch_yahoo_tile(symbol, name):
    """抓取单个 Yahoo Finance 标的，返回对齐 index.html 的 name 和 pct 结构"""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d")
        if hist is not None:
            hist = hist.dropna(subset=["Close"])

        if hist is None or len(hist) < 2:
            print(f"[警告] {name} ({symbol}) 历史数据不足 2 天，返回默认值 0.0")
            return {"name": name, "pct": 0.0}

        prev_close = float(hist["Close"].iloc[-2])
        curr_close = float(hist["Close"].iloc[-1])

        if prev_close == 0:
            return {"name": name, "pct": 0.0}

        pct = ((curr_close - prev_close) / prev_close) * 100
        return {
            "name": name,
            "pct": round(pct, 2),
        }
    except Exception as e:
        print(f"[错误] 抓取 {name} ({symbol}) 失败: {e}")
        return {"name": name, "pct": 0.0}


def fetch_bitcoin_tile():
    """通过 CoinGecko 抓取比特币 24h 涨跌幅（失败时自动回退至 yfinance BTC-USD）"""
    try:
        url = "https://api.coingecko.com/api/v3/simple/price"
        params = {
            "ids": "bitcoin",
            "vs_currencies": "usd",
            "include_24hr_change": "true",
        }
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        pct = float(data["bitcoin"]["usd_24h_change"])
        return {"name": "比特币", "pct": round(pct, 2)}
    except Exception as e:
        print(f"[警告] CoinGecko 获取 BTC 失败，回退至 BTC-USD: {e}")
        return fetch_yahoo_tile("BTC-USD", "比特币")


def fetch_macro_assets():
    """抓取大类资产卡片（10Y美债、现货黄金、WTI原油）"""
    assets = []

    # 1. 10年期美债收益率 (^TNX) - 按基点 (bps) 展示变动
    try:
        tnx = yf.Ticker("^TNX").history(period="5d").dropna(subset=["Close"])
        if len(tnx) >= 2:
            prev_y = float(tnx["Close"].iloc[-2])
            curr_y = float(tnx["Close"].iloc[-1])
            diff_bps = (curr_y - prev_y) * 100
            sign = "+" if diff_bps >= 0 else ""
            assets.append({
                "name": "10Y 美债收益率",
                "price": f"{curr_y:.2f}%",
                "pct": round(diff_bps, 2),
                "chg_text": f"{sign}{diff_bps:.1f} bps",
                "note": "无风险利率锚"
            })
        else:
            assets.append({"name": "10Y 美债收益率", "price": "--", "pct": 0.0, "chg_text": "0.0 bps", "note": "无风险利率锚"})
    except Exception as e:
        print(f"[错误] 抓取 ^TNX 失败: {e}")
        assets.append({"name": "10Y 美债收益率", "price": "--", "pct": 0.0, "chg_text": "0.0 bps", "note": "无风险利率锚"})

    # 2. 现货黄金 (GC=F)
    try:
        gold = yf.Ticker("GC=F").history(period="5d").dropna(subset=["Close"])
        if len(gold) >= 2:
            prev_g = float(gold["Close"].iloc[-2])
            curr_g = float(gold["Close"].iloc[-1])
            pct_g = ((curr_g - prev_g) / prev_g) * 100 if prev_g else 0.0
            assets.append({
                "name": "COMEX 黄金",
                "price": f"${curr_g:,.1f}",
                "pct": round(pct_g, 2),
                "note": "避险与降息预期"
            })
        else:
            assets.append({"name": "COMEX 黄金", "price": "--", "pct": 0.0, "note": "避险与降息预期"})
    except Exception as e:
        print(f"[错误] 抓取 GC=F 失败: {e}")
        assets.append({"name": "COMEX 黄金", "price": "--", "pct": 0.0, "note": "避险与降息预期"})

    # 3. WTI 原油 (CL=F)
    try:
        oil = yf.Ticker("CL=F").history(period="5d").dropna(subset=["Close"])
        if len(oil) >= 2:
            prev_o = float(oil["Close"].iloc[-2])
            curr_o = float(oil["Close"].iloc[-1])
            pct_o = ((curr_o - prev_o) / prev_o) * 100 if prev_o else 0.0
            assets.append({
                "name": "WTI 原油",
                "price": f"${curr_o:.2f}",
                "pct": round(pct_o, 2),
                "note": "通胀与能源定价"
            })
        else:
            assets.append({"name": "WTI 原油", "price": "--", "pct": 0.0, "note": "通胀与能源定价"})
    except Exception as e:
        print(f"[错误] 抓取 CL=F 失败: {e}")
        assets.append({"name": "WTI 原油", "price": "--", "pct": 0.0, "note": "通胀与能源定价"})

    return assets


def discover_available_gemini_models(api_key):
    """查询 Google AI Studio 当前 Key 下真实可用的 Gemini 文本模型"""
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        resp = requests.get(url, timeout=15)
        if resp.status_code != 200:
            return []
        models = resp.json().get("models", [])
        valid = []
        for m in models:
            methods = m.get("supportedGenerationMethods", [])
            name = m.get("name", "").replace("models/", "")
            # 筛选支持对话生成且非 embedding/image/tts 的 gemini 模型
            if "generateContent" in methods and "gemini" in name:
                if not any(x in name for x in ["embedding", "image", "tts", "robotics", "computer-use"]):
                    valid.append(name)
        # 优先选择 flash 系列（速度快、免费额度高）
        flash_models = [m for m in valid if "flash" in m]
        other_models = [m for m in valid if "flash" not in m]
        return flash_models + other_models
    except Exception as e:
        print(f"[警告] 查询可用模型列表失败: {e}")
        return []


def generate_ai_summary(sections_data):
    """调用 OpenAI 兼容接口（Gemini）生成隔夜市场复盘与异动核心逻辑"""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    configured_model = os.getenv("LLM_MODEL", "").strip()

    if not api_key:
        return {
            "headline": "隔夜美股行情速览",
            "summary": "行情数据已更新，但未检测到 LLM_API_KEY 环境变量。",
        }

    # 若未配置 base_url，默认使用 Google 官方 OpenAI 兼容地址
    if not base_url:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai"

    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

    # 整理所有板块数据传给大模型
    lines = []
    for section_title, items in sections_data.items():
        item_strs = []
        for it in items:
            sign = "+" if it["pct"] >= 0 else ""
            if "price" in it:
                chg = it.get("chg_text", f"{sign}{it['pct']}%")
                item_strs.append(f"{it['name']} {it['price']} ({chg})")
            else:
                item_strs.append(f"{it['name']} {sign}{it['pct']}%")
        lines.append(f"【{section_title}】" + "、".join(item_strs))

    market_text = "\n".join(lines)

    prompt = f"""你是一位资深美股与宏观市场分析师。请根据以下隔夜美股、半导体、中概及大类资产最新收盘数据，撰写一份简明专业的早盘复盘：

{market_text}

请严格按以下 JSON 格式返回，不要输出任何额外解释：
{{
  "headline": "一句话主标题概括隔夜市场核心主线（12-20字以内，例如：科技巨头分化纳指微涨，存储芯片全线走强）",
  "summary": "120-200字左右的异动核心逻辑，剖析指数与七姐妹分化原因、半导体/中概股表现，以及美债/黄金/原油传递的宏观定价信号。"
}}"""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # 构建候选模型队列：优先使用用户配置的模型，若返回 404 则自动尝试最新型号及账号可用模型
    candidate_models = []
    if configured_model:
        candidate_models.append(configured_model.replace("models/", ""))
    for fallback in ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3-flash"]:
        if fallback not in candidate_models:
            candidate_models.append(fallback)

    last_error = ""
    res_json = None

    # 尝试调用接口；若初始候选全 404 且使用的是 Google 官方接口，则在线拉取可用模型列表重试
    attempted = set()
    for phase in range(2):
        if phase == 1 and "generativelanguage.googleapis.com" in endpoint:
            discovered = discover_available_gemini_models(api_key)
            print(f"[信息] 动态探测到可用模型: {discovered}")
            for m in discovered[:4]:
                if m not in candidate_models:
                    candidate_models.append(m)

        for model_name in candidate_models:
            if model_name in attempted:
                continue
            attempted.add(model_name)

            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "你是一个严谨的金融数据分析助手，只返回合法的 JSON 字符串。"},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.4,
            }

            try:
                print(f"[信息] 尝试调用模型: {model_name} -> {endpoint}")
                resp = requests.post(endpoint, headers=headers, json=payload, timeout=45)
                if resp.status_code == 404:
                    last_error = f"模型 {model_name} 返回 404（模型名不存在或已下线）"
                    print(f"[警告] {last_error}")
                    continue
                if resp.status_code != 200:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    print(f"[错误] {last_error}")
                    break

                res_json = resp.json()
                print(f"[成功] 模型 {model_name} 调用成功")
                break
            except Exception as e:
                last_error = str(e)
                print(f"[错误] 请求异常: {last_error}")

        if res_json is not None:
            break

    if res_json is None:
        return {
            "headline": "隔夜美股行情速览",
            "summary": f"行情数据已更新，AI 摘要生成暂时超时或异常（{last_error}）。",
        }

    try:
        # 兼容部分网关最外层返回 list 的情况
        if isinstance(res_json, list):
            res_json = res_json[0] if len(res_json) > 0 else {}

        if isinstance(res_json, dict) and "error" in res_json:
            err_detail = res_json["error"]
            if isinstance(err_detail, dict):
                err_detail = err_detail.get("message", str(err_detail))
            raise ValueError(f"网关返回错误: {err_detail}")

        content = ""
        if isinstance(res_json, dict) and "choices" in res_json:
            choices = res_json["choices"]
            if isinstance(choices, list) and len(choices) > 0:
                content = choices[0].get("message", {}).get("content", "").strip()
        elif isinstance(res_json, dict) and "candidates" in res_json:
            candidates = res_json["candidates"]
            if isinstance(candidates, list) and len(candidates) > 0:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    content = parts[0].get("text", "").strip()

        if not content:
            raise ValueError(f"响应中未提取到正文，原始结构键值: {list(res_json.keys()) if isinstance(res_json, dict) else type(res_json)}")

        # 提取大括号内的 JSON（兼容 ```json ... ``` 包裹）
        match = re.search(r"\{[\s\S]*\}", content)
        if match:
            try:
                parsed = json.loads(match.group(0))
                headline = str(parsed.get("headline", "隔夜美股市场复盘")).strip()
                summary = str(parsed.get("summary", content)).strip()
                return {"headline": headline, "summary": summary}
            except json.JSONDecodeError:
                pass

        return {
            "headline": "隔夜美股与大类资产复盘",
            "summary": content,
        }

    except Exception as e:
        print(f"[错误] AI 响应解析异常: {e}")
        return {
            "headline": "隔夜美股行情速览",
            "summary": f"行情数据已更新，AI 摘要解析异常（{str(e)}）。",
        }


def main():
    # 1. 美股指数 (grid-4)
    indices = [
        fetch_yahoo_tile("^GSPC", "标普 500"),
        fetch_yahoo_tile("^IXIC", "纳斯达克"),
        fetch_yahoo_tile("^DJI", "道琼斯"),
        fetch_yahoo_tile("^RUT", "罗素 2000"),
    ]

    # 2. 美股七姐妹 (grid-7)
    mag7 = [
        fetch_yahoo_tile("AAPL", "苹果"),
        fetch_yahoo_tile("MSFT", "微软"),
        fetch_yahoo_tile("NVDA", "英伟达"),
        fetch_yahoo_tile("GOOGL", "谷歌"),
        fetch_yahoo_tile("AMZN", "亚马逊"),
        fetch_yahoo_tile("META", "Meta"),
        fetch_yahoo_tile("TSLA", "特斯拉"),
    ]

    # 3. 芯片·存储 (grid-5)
    chips = [
        fetch_yahoo_tile("TSM", "台积电"),
        fetch_yahoo_tile("AVGO", "博通"),
        fetch_yahoo_tile("AMD", "AMD"),
        fetch_yahoo_tile("MU", "美光科技"),
        fetch_yahoo_tile("WDC", "西部数据"),
    ]

    # 4. 加密·中概 (grid-5)
    crypto_china = [
        fetch_bitcoin_tile(),
        fetch_yahoo_tile("COIN", "Coinbase"),
        fetch_yahoo_tile("KWEB", "中概互联ETF"),
        fetch_yahoo_tile("BABA", "阿里巴巴"),
        fetch_yahoo_tile("PDD", "拼多多"),
    ]

    # 5. 大类资产 (grid-3)
    assets = fetch_macro_assets()

    # 生成 AI 复盘摘要
    ai_insight = generate_ai_summary({
        "美股指数": indices,
        "美股七姐妹": mag7,
        "芯片·存储": chips,
        "加密·中概": crypto_china,
        "大类资产": assets,
    })

    # 生成北京时间 (UTC+8) 日期与时间戳
    bj_tz = timezone(timedelta(hours=8))
    now_dt = datetime.now(bj_tz)
    date_str = now_dt.strftime("%Y-%m-%d")
    updated_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    output_data = {
        "headline": ai_insight["headline"],
        "date": date_str,
        "updated_at": updated_str,
        "indices": indices,
        "mag7": mag7,
        "chips": chips,
        "crypto_china": crypto_china,
        "assets": assets,
        "summary": ai_insight["summary"],
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"[成功] data.json 已按板块结构生成，更新时间: {updated_str}")


if __name__ == "__main__":
    main()
