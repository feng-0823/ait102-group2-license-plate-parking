# 项目约定

- 目标：AIT102 车牌识别与停车管理小组项目；当前以 GUI 学习及模拟演示为主。
- 根目录 `gui.py` 为运行入口；保留用户现有代码修改，不自动用归档版本覆盖。
- `archive/gui_versions/` 保存 GUI 历史版本，`archive/废稿/` 保存早期方案。
- `docs/` 保存项目设计和分工；`作业说明/` 保存课程要求。
- 运行：`python gui.py`；依赖 Python Tkinter 和 Pillow。
- 测试：`python -m unittest discover -s tests -v`。现有测试面向停车场接口，图书学习示例与其不兼容。
- 修改文件路径后核对引用；移动原始文档时保持内容完整。
- 不提交凭据、Python 缓存或本地停车记录。
