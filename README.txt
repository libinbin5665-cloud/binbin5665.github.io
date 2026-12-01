李彬彬｜Python 医学数据分析课程报告
当前单位：北京大学第二临床医学院

1. report.pdf 为 LaTeX 编译的正式报告，包含第一部分个人主页说明与第二部分完整数据分析。
2. report.tex 为可编辑源文件；Windows 使用 XeLaTeX 编译两次。Overleaf/Linux 将 fontset=windows 改为 fontset=fandol，选择 XeLaTeX。
3. 分析复现：Python 3.12 或兼容版本；pip install -r requirements.txt；python analysis.py。CSV 已包含，无需申请 PIC 权限。
4. data/wdbc.csv 为公开数据随包副本导出；恶性=1、良性=0，row_id 是本地行标识。来源与许可详见 DATA_SOURCE.txt。
5. results/ 包含完整统计表、划分、逐行预测、交叉验证结果与指标；figures/ 包含 PNG 和矢量 PDF 图表。
6. 主页与项目网页源代码在完整交付包的 website/。可以直接打开 index.html；需要重新托管时，上传 website/ 全部文件。
7. 本次结果：逻辑回归 AUC 0.996，准确率 96.49%，阈值0.50下TP=39、TN=71、FP=1、FN=3。网页滑块仅作同一测试集上的教学探索。
8. 封面如需学号、正式课程名称或任课教师信息，可在 report.tex 相应位置补充。

主页：https://libinbin5665-cloud.github.io/binbin5665.github.io
项目：https://libinbin5665-cloud.github.io/binbin5665.github.io/project.html
