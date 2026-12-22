# 双栏 LaTeX 论文工程（编译说明）

本目录为自包含、可直接上传 Overleaf 或使用本地 TeX Live 编译的双栏中文期刊排版工程。

## 文件清单
- `main.tex`：主稿（`ctexart` 双栏版式，前置单栏中英文标题与结构化摘要，正文双栏，宽幅图表跨双栏，`booktabs` 三线表，编号公式与参考文献）。
- `figures/`：高清矢量 PDF 与 300 DPI PNG 插图。

## 编译方式
- **Overleaf**：将整个 `paper_latex/` 目录打包上传，在 *Menu → Compiler* 中选择 **`XeLaTeX`**，点击 *Recompile* 即可（建议编译两次以刷新交叉引用）。
- **本地 TeX Live**：
  ```bash
  xelatex main.tex && xelatex main.tex
  ```

> 注：本环境未预装 `xelatex` / `pandoc`，因此提供完整源码供在 Overleaf 或本地 TeX 环境直接编译输出印刷级 PDF。投稿前请补充首页作者、单位、中图分类号、基金项目并核验参考文献卷期页码。
