#!/usr/bin/env bash
# 文献检索小工具：不用搜索引擎，直接打 arXiv / OpenAlex / GitHub 的公开 API。
#
# 用法：
#   bash litsearch.sh arxiv 'reproduction' 'robot learning'
#   bash litsearch.sh arxiv-exact 'LeRobot config audit'
#   bash litsearch.sh openalex 'benchmark audit robot learning'
#   bash litsearch.sh gh 'pusht success rate'          # 在 huggingface/lerobot 里搜 issue
#
# 为什么写它：Bing/Google/DuckDuckGo 对本机是反爬的（能连上、抓不到结果），
# 而学术检索本来就不该靠搜索引擎——arXiv 的 abs:"..." 精确查询比语义搜索准得多。
set -uo pipefail

mode=${1:?用法: litsearch.sh arxiv|arxiv-exact|openalex|gh <关键词...>}
shift
q="$*"
enc=$(python3 -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "$q")

case "$mode" in
  arxiv)
    # 所有词都要出现在标题/摘要里（AND），按提交时间倒序
    terms=$(python3 - "$q" <<'PY'
import sys, urllib.parse
words = sys.argv[1].split()
print('+AND+'.join(f'all:%22{urllib.parse.quote(w)}%22' for w in words))
PY
)
    url="https://export.arxiv.org/api/query?search_query=${terms}&max_results=10"
    ;;
  arxiv-exact)
    # 按相关度排序（arXiv 默认），而不是按日期——按日期排会把最新但无关的论文顶到前面
    url="https://export.arxiv.org/api/query?search_query=abs:%22${enc}%22&max_results=10"
    ;;
  openalex)
    url="https://api.openalex.org/works?search=${enc}&per-page=10&sort=publication_date:desc&filter=from_publication_date:2024-01-01"
    ;;
  gh)
    url="https://api.github.com/search/issues?q=repo:huggingface/lerobot+${enc}&per_page=10"
    ;;
  *) echo "未知模式: $mode"; exit 1 ;;
esac

case "$mode" in
  arxiv|arxiv-exact)
    curl -s --max-time 25 "$url" | python3 -c '
import sys, re
x = sys.stdin.read()
for m in re.finditer(r"<entry>.*?</entry>", x, re.S):
    e = m.group(0)
    t = re.search(r"<title>(.*?)</title>", e, re.S)
    d = re.search(r"<published>(.*?)</published>", e, re.S)
    i = re.search(r"<id>(.*?)</id>", e, re.S)
    title = " ".join(t.group(1).split()) if t else "?"
    print("%s  %s" % (d.group(1)[:10] if d else "?", title[:95]))
    if i: print("           ", i.group(1))
'
    ;;
  openalex)
    curl -s --max-time 25 "$url" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("命中", d["meta"]["count"], "条（显示前 10）")
for w in d["results"]:
    print("  %s  %s" % (w["publication_year"], (w["title"] or "")[:95]))
    if w.get("doi"): print("            ", w["doi"])
'
    ;;
  gh)
    curl -s --max-time 25 "$url" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("命中", d.get("total_count", 0), "条")
for it in d.get("items", []):
    print("  %-6s %s  #%d  %s" % (it["state"], it["created_at"][:10], it["number"], it["title"][:75]))
    print("            ", it["html_url"])
'
    ;;
esac