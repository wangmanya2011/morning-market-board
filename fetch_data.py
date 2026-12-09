import os
import json
import re
from datetime import datetime, timezone, timedelta
import requests
import yfinance as yf


def fetch_yahoo_ticker(symbol, name, category):
    """安全抓取单个 Yahoo Finance 标的最新收盘价与涨跌幅"""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d")
        if hist is None or len(hist) < 2:
            print(f"[警告] {name} ({symbol}) 历史数据不足 2 天，跳过")
            return None

        # 过滤掉可能的 NaN 空值行
        hist = hist.dropna(subset=["Close"])
        if len(hist) < 2:
            return None

        prev_close = float(hist["Close"].iloc[-2])
        curr_close = float(hist["Close"].iloc[-1])

        if prev_close == 0:
            return None

        change = curr_close - prev_close
        change_pct = (change / prev_close) * 100

        return {
            "symbol": symbol,
            "name": name,
            "category": category,
            "price": round(curr_close, 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 2),
        }
    except Exception as e:
        print(f"[错误] 抓取 {name} ({symbol}) 失败: {e}")
        return None


def fetch_bitcoin():
    """通过 CoinGecko 免费接口抓取比特币最新价格与 24h 涨跌幅（失败时自动回退至 yfinance BTC-USD）"""
    try:
        url = "[https://api.coingecko.com/api/v3/simple/price](https://api.coingecko.com/api/v3/simple/price)"
        params = {
            "ids": "bitcoin",
            "vs_currencies": "usd",
            "include_24hr_change": "true",
        }
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        btc_info = data.get("bitcoin", {})
        price = float(btc_info["usd"])
        change_pct = float(btc_info["usd_24h_change"])
        prev_price = price / (1 + change_pct / 100)
        change = price - prev_price

        return {
            "symbol": "BTC",
            "name": "比特币 (BTC)",
            "category": "commodity",
            "price": round(price, 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 2),
        }
    except Exception as e:
        print(f"[警告] CoinGecko 获取 BTC 失败，尝试回退至 BTC-USD: {e}")
        return fetch_yahoo_ticker("BTC-USD", "比特币 (BTC)", "commodity")


def generate_ai_summary(market_items):
    """调用 OpenAI 兼容接口（Gemini）生成隔夜市场复盘与异动逻辑"""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()

    if not api_key or not base_url:
        return {
            "headline": "未配置大模型密钥",
            "summary": "行情数据已更新，但未检测到 LLM_API_KEY 或 LLM_BASE_URL 环境变量。",
        }

    # 自动补全 /chat/completions 路径
    if base_url.endswith("/chat/completions"):
        endpoint = base_url
    else:
        endpoint = f"{base_url}/chat/completions"

    # 整理行情文本供大模型分析
    lines = []
    for item in market_items:
        sign = "+" if item["change_pct"] >= 0 else ""
        lines.append(
            f"- {item['name']} ({item['symbol']}): 收盘 {item['price']}, 涨跌幅 {sign}{item['change_pct']}%"
        )
    market_text = "\n".join(lines)

    prompt = f"""你是一位资深美股与宏观市场分析师。请根据以下隔夜美股及大宗商品最新收盘数据，用简明专业的中文撰写一份早盘复盘摘要：

{market_text}

请严格按以下 JSON 格式返回，不要输出任何额外解释：
{{
  "headline": "一句话概括隔夜市场整体基调（15-25字以内，例如：科技股领涨纳指走强，避险情绪降温黄金微跌）",
  "summary": "120-200字左右的核心复盘逻辑，点明指数分化原因、核心科技龙头表现以及美债/黄金/原油/比特币等大类资产传递的宏观信号。"
}}"""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一个严谨的金融数据分析助手，只返回合法的 JSON 字符串。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
    }

    try:
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=45)
        resp.raise_for_status()
        res_json = resp.json()

        # 兼容部分 API 网关最外层返回 list 的情况，例如 [{"choices": [...]}]
        if isinstance(res_json, list):
            if len(res_json) > 0:
                res_json = res_json[0]
            else:
                raise ValueError("API 返回了空列表 []")

        # 检查是否包含网关层返回的 error 字段
        if isinstance(res_json, dict) and "error" in res_json:
            err_detail = res_json["error"]
            if isinstance(err_detail, dict):
                err_detail = err_detail.get("message", str(err_detail))
            raise ValueError(f"网关返回错误: {err_detail}")

        # 兼容标准 OpenAI 格式及部分 Gemini 原生 candidates 格式
        content = ""
        if isinstance(res_json, dict) and "choices" in res_json:
            choices = res_json["choices"]
            if isinstance(choices, list) and len(choices) > 0:
                message = choices[0].get("message", {})
                content = message.get("content", "").strip()
        elif isinstance(res_json, dict) and "candidates" in res_json:
            candidates = res_json["candidates"]
            if isinstance(candidates, list) and len(candidates) > 0:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    content = parts[0].get("text", "").strip()

        if not content:
            raise ValueError(f"未能从响应中提取正文，原始结构键值: {list(res_json.keys()) if isinstance(res_json, dict) else type(res_json)}")

        # 提取大括号内的 JSON（防止模型包裹 ```json ... ``` 或附带前缀文字）
        match = re.search(r"\{[\s\S]*\}", content)
        if match:
            try:
                parsed = json.loads(match.group(0))
                headline = str(parsed.get("headline", "隔夜美股市场复盘")).strip()
                summary = str(parsed.get("summary", content)).strip()
                return {"headline": headline, "summary": summary}
            except json.JSONDecodeError:
                pass

        # 若模型返回的是纯文本而非 JSON，直接作为摘要展示
        return {
            "headline": "隔夜美股与大类资产复盘",
            "summary": content,
        }

    except Exception as e:
        print(f"[错误] AI 摘要生成异常: {e}")
        return {
            "headline": "行情数据已正常更新",
            "summary": f"行情数据已更新，AI 摘要生成暂时超时或异常（{str(e)}）。",
        }


def main():
    # 定义需要监控的核心标的
    tickers_config = [
        # 核心指数与宏观指标
        ("^GSPC", "标普 500", "index"),
        ("^IXIC", "纳斯达克", "index"),
        ("^DJI", "道琼斯", "index"),
        ("^RUT", "罗素 2000", "index"),
        ("^VIX", "恐慌指数 VIX", "index"),
        ("^TNX", "10年期美债收益率", "index"),
        # 科技巨头与核心个股
        ("NVDA", "英伟达 (NVDA)", "stock"),
        ("AAPL", "苹果 (AAPL)", "stock"),
        ("MSFT", "微软 (MSFT)", "stock"),
        ("GOOGL", "谷歌 (GOOGL)", "stock"),
        ("AMZN", "亚马逊 (AMZN)", "stock"),
        ("META", "Meta (META)", "stock"),
        ("TSLA", "特斯拉 (TSLA)", "stock"),
        ("TSM", "台积电 (TSM)", "stock"),
        # 大宗商品与汇率
        ("GC=F", "现货黄金", "commodity"),
        ("CL=F", "WTI 原油", "commodity"),
        ("DX-Y.NYB", "美元指数", "commodity"),
    ]

    results = []
    for symbol, name, category in tickers_config:
        item = fetch_yahoo_ticker(symbol, name, category)
        if item:
            results.append(item)

    # 追加比特币数据
    btc_item = fetch_bitcoin()
    if btc_item:
        results.append(btc_item)

    # 生成 AI 复盘分析
    ai_insight = generate_ai_summary(results)

    # 生成北京时间（UTC+8）更新时间戳
    bj_tz = timezone(timedelta(hours=8))
    now_bj = datetime.now(bj_tz).strftime("%Y-%m-%d %H:%M:%S")

    output_data = {
        "updated_at": now_bj,
        "headline": ai_insight["headline"],
        "summary": ai_insight["summary"],
        "items": results,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"[成功] 已更新 {len(results)} 项行情数据，更新时间: {now_bj}")


if __name__ == "__main__":
    main()
