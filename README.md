# 我的 AI 芯片软件实习手册

换一台电脑后，我可以从这里找回经手的测试，以及当时为什么这样测。要给别人演示时，我用另一个仓库里的独立 CPU 实验。[个人作品集](https://github.com/derrickzhou0-coder/ai-systems-learning)

| 我想找什么 | 从哪里开始 |
| --- | --- |
| 回看一个算子的固定输入、随机参数和比较方式 | [65 项算子和补充回归的逐文件索引](operator-tests/INDEX.md) |
| 理解共用函数和各批版本 | [源码归档说明](operator-tests/README.md) |
| 回顾实习做了什么，准备向带教或面试官介绍 | [交付、基础与个人学习](notes/retrospective.md) |
| 再遇到精度错误、加载失败或超时时怎么判断 | [四个排障案例](notes/debugging.md) |
| 把前端、编译器、Runtime 和芯片串起来 | [从一行算子到设备结果](notes/compiler-path.md) |
| 交接工作或在新项目里复用检查方法 | [测试交付与协作](notes/delivery.md) |

源码部分按本人确认可保存的算子测试范围归档。后续工程的优化只记判断方法。打开源码时会看到原项目的 fixture 和依赖名称；这些文件适合在这里阅读和核对，设备回归仍需要相应的工程环境。

换机后用自己的 GitHub 账号打开此仓库，或在新机器上执行以下命令。完整性检查只用 Python 标准库。

```shell
git clone https://github.com/derrickzhou0-coder/ai-internship-notebook.git
cd ai-internship-notebook
python verify_archive.py
```
