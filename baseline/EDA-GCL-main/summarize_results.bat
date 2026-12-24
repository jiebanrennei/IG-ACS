@echo off
REM ==========================================
REM 汇总 EDA-GCL 基线实验结果
REM ==========================================

cd /d D:\binZhao\IG-ACS\baseline\EDA-GCL-main\zhebi

echo ==========================================
echo EDA-GCL 基线实验结果汇总
echo ==========================================
echo.

REM 创建结果汇总文件
echo EDA-GCL 基线实验结果汇总 > results_summary.txt
echo ==========================================  >> results_summary.txt
echo. >> results_summary.txt

REM ACM 结果
echo [ACM 数据集] >> results_summary.txt
echo. >> results_summary.txt

for %%m in (random degree dice marginal) do (
    echo === %%m 遮蔽 === >> results_summary.txt
    echo 训练结果: >> results_summary.txt
    type logs\ACM_%%m_train.log | findstr /C:"micro_f1" >> results_summary.txt
    echo 社区搜索结果: >> results_summary.txt
    type logs\ACM_%%m_search.log | findstr /C:"F1:" /C:"ARR" /C:"MDR" /C:"ACS" >> results_summary.txt
    echo. >> results_summary.txt
)

REM DBLP 结果
echo [DBLP 数据集] >> results_summary.txt
echo. >> results_summary.txt

for %%m in (random degree dice marginal) do (
    echo === %%m 遮蔽 === >> results_summary.txt
    echo 训练结果: >> results_summary.txt
    type logs\DBLP_%%m_train.log | findstr /C:"micro_f1" >> results_summary.txt
    echo 社区搜索结果: >> results_summary.txt
    type logs\DBLP_%%m_search.log | findstr /C:"F1:" /C:"ARR" /C:"MDR" /C:"ACS" >> results_summary.txt
    echo. >> results_summary.txt
)

REM IMDB 结果
echo [IMDB 数据集] >> results_summary.txt
echo. >> results_summary.txt

for %%m in (random degree dice marginal) do (
    echo === %%m 遮蔽 === >> results_summary.txt
    echo 训练结果: >> results_summary.txt
    type logs\IMDB_%%m_train.log | findstr /C:"micro_f1" >> results_summary.txt
    echo 社区搜索结果: >> results_summary.txt
    type logs\IMDB_%%m_search.log | findstr /C:"F1:" /C:"ARR" /C:"MDR" /C:"ACS" >> results_summary.txt
    echo. >> results_summary.txt
)

echo 结果已保存到: results_summary.txt
echo.

REM 显示结果
type results_summary.txt

pause
