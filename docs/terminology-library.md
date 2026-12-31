# 本地专业术语库

当前提供英语 → 简体中文的 202 条项目维护词条：生物医药 78 条、化学/纳米材料 67 条、AI 57 条。部分单复数拼写分别收录，不等于 202 个独立科学概念。内置词库只收录短术语。

## 使用

在图形界面的“专业术语库（本地）”中选择领域、查询术语、导入 JSON/CSV/TSV，或导出当前词库。领域和导入文件只作用于当前翻译任务；关闭“自动提取术语”仍会采用所选词库。默认选中三个领域。

RetainPDF 将术语转换为保护标记，经结构检查后还原；Fast 和 GUI BabelDOC 在调用翻译器前保护术语、在输出后还原。模型丢失或重复标记时会拒绝该译文，不静默采用错误结果。源文没有出现的词条不添加到译文，最长匹配优先，原有公式标记保持独立。这里只提供文字层翻译的词库，图内标注仍沿用现有处理。

上传文件中的 `approved`（默认值）和 `curated` 词条用于翻译；`candidate` 只供查询和核对。同文件的冲突译法会报告具体行号；自定义词条覆盖内置词条的相同原文。术语库、保护映射和完整译文证明共同决定缓存复用；修改词库后不复用旧的整段证明。候选重译和接受沿用原文档保存的词库快照。

## 编辑格式

最简单的 JSON：

```json
{
  "molecular docking": "分子对接",
  "DNA nanoflower": "DNA纳米花"
}
```

完整 JSON 见 [terminology-example.json](terminology-example.json)。可用字段为 `source`、`target`、`domain`、`status`、`origin`、`reference`、`case_sensitive` 和 `aliases`（数组）。源文最多 120 字符，译文最多 160 字符；术语中不允许控制字符和翻译占位符。此版本只处理英文到简体中文，其他语言不注入这份中文词库。

CSV/TSV 使用 UTF-8，可带 BOM：

```csv
source,target,domain,status,reference
molecular docking,分子对接,biomedical,approved,https://meshb.nlm.nih.gov/
DNA nanoflower,DNA纳米花,chemistry,approved,
```

文件最大 8 MiB、10000 条。ECDICT 的 `word,translation` 格式也可导入，但多义释义始终作为 `candidate`：先筛选对应领域、选择确切译法，转换成 `source,target,status=approved` 后再采用。不要直接把整部通用词典当成论文的强制替换表。

## 命令行与 Python

```bash
python -m pdf2zh.term_library search '分子对接'
python -m pdf2zh.term_library export my-terms.json --domains biomedical,chemistry,ai
python -m pdf2zh.term_library validate my-terms.json
pdf2zh paper.pdf -s ollama:pdfmathtranslate-hymt2-fast:latest --glossary my-terms.json
pdf2zh paper.pdf --term-domains biomedical,chemistry
```

安装本项目后也可使用 `pdf2zh-terms`。PDF 命令行的词库参数当前用于 Fast 后端；RetainPDF 和 BabelDOC 可在 GUI 中使用，也可通过 Python API 传入 `term_library`。CLI 的 `--babeldoc` / precise 不会静默接受自定义词库参数。

```python
from pdf2zh.term_library import resolve_library
from pdf2zh.retain_backend import translate_retain
from pdf2zh.translator import OllamaTranslator

library = resolve_library(['biomedical', 'chemistry', 'ai'], 'my-terms.json')
translate_retain('paper.pdf', 'output', OllamaTranslator,
    envs={'OLLAMA_HOST': 'http://127.0.0.1:11434',
          'OLLAMA_MODEL': 'pdfmathtranslate-hymt2-fast:latest'},
    lang_in='en', lang_out='zh', term_library=library)
```

## 来源与授权

内置中文偏好译法由本项目维护，不是官方 MeSH 中文译本或 IUPAC 标准译本。词条的 `reference` 是科学概念查询资源，不表示该机构认证了对应中文译法。数据随项目采用 AGPL-3.0，未复制第三方词典正文。

使用 Exa 与 GitHub 核查的资源：

| 资源 | 本轮用途与边界 |
| --- | --- |
| [NLM MeSH](https://www.nlm.nih.gov/databases/download/mesh.html) | 生物医学概念查验资源；[数据条款](https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html)明确翻译文件不包含在同一授权中，本项目未内嵌 MeSH 中文数据。 |
| [IUPAC Gold Book](https://goldbook.iupac.org/) | 化学概念查询资源；未复制或内嵌其定义全文。 |
| [scikit-learn glossary](https://scikit-learn.org/stable/glossary.html) | 机器学习概念查询资源；未复制或内嵌其定义全文。 |
| [ECDICT](https://github.com/skywind3000/ECDICT) | 通用英汉词典，仓库[标注 MIT](https://github.com/skywind3000/ECDICT/blob/master/LICENSE)，支持本地筛选后的候选导入；未下载或内嵌整库。 |
| [Med-Terms](https://github.com/dhchenx/med-terms) | 仓库代码可用，但 README 明确不附带 MedDRA 数据；未将代码许可证当作医学数据授权。 |

初始词库是可审阅的偏好译法，不覆盖所有领域，也不能代替整篇语义、数值、公式和页面验收。
