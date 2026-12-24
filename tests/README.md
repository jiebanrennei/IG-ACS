# 测试

根目录的单元测试集中在这里，不参与训练或社区搜索。

统一运行：`python run.py test`。
单项运行：`python -m unittest tests.test_query_boundary_repair -v`。
标准发现：`python -m unittest discover -s tests -t . -v`。

请从项目根目录运行，部分测试会读取训练脚本检查参数与接口。
第三方baseline和数据集自带的测试仍留在各自目录。
