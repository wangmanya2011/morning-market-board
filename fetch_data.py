import json
import os
from datetime import datetime, timezone, timedelta
import requests
import yfinance as yf

# 1. 配置各板块标的（Anthropic 未上市，此处替换为博通 AVGO，也可按需改为 TSM）
GROUPS = {
    "indices": [
        ("标普500", "^GSPC"),
        ("纳斯达克", "^IXIC"),
        ("道琼斯", "^DJI"),
        ("费城半导体", "^SOX"),
    ],
    "mag7": [
        ("特斯拉", "TSLA"),
        ("英伟达", "NVDA"),
        ("亚马逊", "AMZN"),
        ("谷歌", "GOOGL"),
        ("苹果", "AAPL"),
        ("微软", "MSFT"),
        ("Meta", "META"),
    ],
    "chips": [
        ("西部数据", "WDC"),
        ("美光", "MU"),
        ("AMD", "AMD"),
        ("Arm", "ARM"),
        ("博通", "AVGO"),
    ],
    "crypto_china": [
        ("Coinbase", "COIN"),
        ("携程", "TCOM"),
        ("拼多多", "PDD"),
        ("中概金龙", "^HXC"),
    ]
}

ASSETS = [
    ("现货黄金", "GC=F", "{:,.0f}", "%"),
    ("现货白银", "SI=F", "{:.2f}", "%"),
    ("WTI 原油", "CL=F", "{:.2f}", "%"),
    ("布伦特原油", "BZ=F", "{:.2f}", "%"),
    ("10Y 美债", "^TNX", "{:.3f}%", "bp"),
]

def fetch_yf_data():
    all_symbols = [sym for grp in GROUPS.values() for _, sym in grp] + [a[1] for a in ASSETS]
    df = yf.download(all_symbols, period="5d", interval="1d", progress=False)["Close"]
    
    stats = {}
    for sym in all_symbols:
        series = df[sym].dropna()
        prev_val = float(series.iloc[-2])
        curr_val = float(series.iloc[-1])
        pct = ((curr_val - prev_val) / prev_val) * 100
        diff_bp = (curr_val - prev_val) * 100  # 10Y美债基点变化
        stats[sym] = {"price": curr_val, "pct": pct, "diff_bp": diff_bp}
    return stats

def fetch_btc():
    url = "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd&include_24hr_change=true"
    res = requests.get(url, timeout=10).json()
    return {
        "price": res["bitcoin"]["usd"],
        "pct": res["bitcoin"]["usd_24h_change"]
    }

def fetch_top_news(symbols):
    headlines = []
    for sym in symbols[:3]:
        try:
            news = yf.Ticker(sym).news[:2]
            for n in news:
                title = n.get("content", {}).get("title") or n.get("title")
                if title:
                    headlines.append(f"[{sym}] {title}")
        except Exception:
            pass
    return "\n".join(headlines)

def generate_ai_summary(market_snapshot, news_text):
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = os.getenv("LLM_MODEL", "deepseek-chat")

    if not api_key:
        return {
            "headline": "美股隔夜行情速览",
            "summary": "未配置 LLM_API_KEY，请在 GitHub Secrets 中配置大模型密钥以自动生成每日异动逻辑与新闻归因。",
            "asset_notes": {}
        }

    prompt = f"""
你是资深美股与宏观交易员。请根据以下隔夜市场收盘数据与最新新闻，输出一段精炼的晨间复盘 JSON：
【行情数据】
{market_snapshot}

【相关新闻】
{news_text}

严格按以下 JSON 格式输出（不要包含 Markdown 代码块标记）：
{{
  "headline": "10字以内的震撼主标题，点出昨晚最大异动（如：特斯拉一夜跌掉一成）",
  "summary": "110字以内的核心逻辑总结：点明领涨/领跌龙头及背后原因，再对比大盘分化格局与中概/加密表现。",
  "asset_notes": {{
    "现货黄金": "6字以内简短点评（如：盘中冲高回落）",
    "现货白银": "6字以内简短点评",
    "WTI 原油": "6字以内简短点评",
    "布伦特原油": "6字以内简短点评",
    "10Y 美债": "6字以内简短点评",
    "比特币": "6字以内简短点评"
  }}
}}
"""
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3
        },
        timeout=30
    ).json()

    content = resp["choices"][0]["message"]["content"].strip()
    content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(content)

def main():
    stats = fetch_yf_data()
    btc = fetch_btc()

    # 组装各分组数据
    result = {}
    all_equities = []
    for grp_name, items in GROUPS.items():
        result[grp_name] = []
        for name, sym in items:
            item_data = {"name": name, "sym": sym, "pct": round(stats[sym]["pct"], 2)}
            result[grp_name].append(item_data)
            all_equities.append(item_data)

    # 把比特币插入加密·中概分组
    result["crypto_china"].insert(3, {"name": "比特币", "sym": "BTC", "pct": round(btc["pct"], 2)})

    # 找出涨跌幅绝对值最大的3只股票抓取新闻
    movers = sorted(all_equities, key=lambda x: abs(x["pct"]), reverse=True)
    news_text = fetch_top_news([m["sym"] for m in movers])
    snapshot_text = "\n".join([f"{m['name']}({m['sym']}): {m['pct']:+.2f}%" for m in movers])

    ai_out = generate_ai_summary(snapshot_text, news_text)
    notes = ai_out.get("asset_notes", {})

    # 组装大类资产卡片
    assets_list = []
    for name, sym, fmt, unit in ASSETS:
        s = stats[sym]
        if unit == "bp":
            chg_text = f"{s['diff_bp']:+.1f}bp"
            pct_val = s["diff_bp"]
        else:
            chg_text = f"{s['pct']:+.2f}%"
            pct_val = s["pct"]
        assets_list.append({
            "name": name,
            "price": fmt.format(s["price"]),
            "pct": round(pct_val, 2),
            "chg_text": chg_text,
            "note": notes.get(name, "")
        })

    # 加入比特币卡片
    assets_list.append({
        "name": "比特币",
        "price": f"{btc['price']:,.0f}",
        "pct": round(btc["pct"], 2),
        "chg_text": f"{btc['pct']:+.2f}%",
        "note": notes.get("比特币", "")
    })

    tz_cn = timezone(timedelta(hours=8))
    now_cn = datetime.now(tz_cn)
    weekdays = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

    output = {
        "headline": ai_out["headline"],
        "date": f"{now_cn.month}/{now_cn.day} {weekdays[now_cn.weekday()]}",
        "updated_at": now_cn.strftime("%Y-%m-%d %H:%M"),
        "indices": result["indices"],
        "mag7": result["mag7"],
        "chips": result["chips"],
        "crypto_china": result["crypto_china"],
        "assets": assets_list,
        "summary": ai_out["summary"]
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
