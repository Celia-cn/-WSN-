# 西小风

基于环境监测传感网络与深度学习的城市空气质量智能预测系统。国控站（北京奥体中心 1011A、重庆北碚天生 1416A）作为传感观测平面，离线训练双层 LSTM 预测下一小时 PM2.5，在线 FastAPI 按站展示观测、到期回测与未到期滚动预测。

路径约定见 `paths.py`：清洗表、实时档案、镜像预报缓存分别在 `data/processed`、`data/live`、`data/cache`；模型与用户档案在 `artifacts/`。

---

## 运行环境要求

- 操作系统：Windows 10/11（本项目在此环境下开发与演示）
- Python：3.10 或 3.11（开发机为 3.11.9）
- 内存：建议 8 GB 及以上（需加载 LSTM 权重与滑窗张量 `artifacts/sequences.pt`）
- 磁盘：源码与数据合计约 150 MB 起，含 `sequences.pt` 时约 250 MB
- 网络：启动后约每 15 分钟拉取天气网小时数据；图表脚本从 CDN 加载 ECharts。无网时仍可打开已有本地档案与模型，实时入库会失败
- 可选：NVIDIA GPU（当前仓库按 CPU 版 PyTorch 即可运行推理）

依赖包（可用 `pip install` 一次装齐）：

```bash
pip install fastapi uvicorn pandas numpy torch joblib scikit-learn matplotlib jinja2
```

开发时使用的版本供对照：fastapi 0.143、uvicorn 0.54、pandas 3.0、numpy 2.4、torch 2.12（CPU）、joblib 1.5、scikit-learn 1.8、matplotlib 3.10、jinja2 3.1。不必与上述版本完全一致，但 Python 建议 3.10+。

---

## 密钥获取方式

出行建议与智慧管家默认调用智谱开放平台大模型。密钥写在项目根目录 `.env` 的 `LLM_API_KEY`，**不要把填好的密钥提交给他人**。

1. 打开 https://open.bigmodel.cn/ 注册并登录智谱开放平台。
2. 进入控制台，创建 API Key。
3. 打开根目录 `.env`，将密钥填到 `LLM_API_KEY=` 后面，保存文件。
4. 重启 Web 服务使配置生效。

`.env` 中其余项一般不用改：

```
LLM_API_KEY=
LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
LLM_MODEL=glm-4-flash-250414
```

未填写 `LLM_API_KEY` 时，建议与管家使用规则模板兜底，登录、分站数据、LSTM 曲线与回测仍可运行。

---

## 项目启动方式

在仓库根目录（与 `main.py` 同级）打开终端：

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

浏览器访问 http://127.0.0.1:8000 。

| 项 | 值 |
|---|---|
| 演示账号 | `demo` |
| 密码 | `demo123` |
| 权限 | 管理员（可进入 AI 管理） |

停止服务：在运行 uvicorn 的终端按 `Ctrl+C`。关机或睡眠后入库循环会停止，下次需重新执行上述启动命令。

离线训练（可选，仓库已含训练结果，演示不必重训）：

```bash
python data_cleaning.py
python train.py
```

---


## 代码文件

相对路径均以仓库根目录为准。

### 后端与训练

| 相对路径 | 作用 |
|---|---|
| `main.py` | FastAPI 应用入口：登录会话、分站数据集与曲线接口、LSTM 到期回测与末窗滚动、建议预生成、智慧管家与 AI 管理、15 分钟实时入库循环。 |
| `paths.py` | 统一数据、模型、静态资源目录的路径。 |
| `data_cleaning.py` | 读取 PRSA 历史与奥体实时档案，做 24 小时限制插值、31 维特征、按时间 70/10/20 划分，写出清洗表、scaler 与 `sequences.pt`。 |
| `train.py` | 训练双层 LSTM（隐层 64、Dropout 0.2、早停），保存 `artifacts/best_lstm_model.pth`，测试集反归一化 RMSE/MAE。 |
| `fetch_aotizhongxin.py` | 从天气网拉取奥体 / 北碚小时浓度与气象，按站写入 `data/live/` 下两份 CSV，互不覆盖。 |
| `fetch_mirror_earth.py` | 抓取镜像地球站页公开近 30 日日均与 CAMS 预报，缓存到 `data/cache/mirror_forecast_*.json`。 |
| `plot_preprocessing_figures.py` | 根据清洗逻辑画出周期编码、滑窗示意，输出到 `figures/`。 |

### 前端页面（Jinja）

| 相对路径 | 作用 |
|---|---|
| `templates/base.html` | 已登录页公共壳：顶栏、侧栏导航、静态资源引用。 |
| `templates/login.html` | 登录 / 注册页。 |
| `templates/index.html` | 数据总览：筛选、主图、六项浓度、建议、气象与未来两小时。 |
| `templates/predict.html` | 预测分析：观测 / 到期回测 / 未到期滚动三线对照。 |
| `templates/pollutants.html` | 污染指数：六项浓度卡片与日均折线。 |
| `templates/meteo.html` | 环境气象：气温、气压、风速等。 |
| `templates/history.html` | 实际观测：只画已发生的小时与日均，不夹预测线。 |
| `templates/profile.html` | 个人中心：城市站点、历史/预测天数、提醒与改密。 |
| `templates/butler.html` | 智慧管家对话页。 |
| `templates/ai_admin.html` | 管理员维护屏蔽词与知识库。 |

### 前端脚本与样式

| 相对路径 | 作用 |
|---|---|
| `static/app.js` | 主站逻辑：站点偏好、数据集与主图请求、换站清缓存、总览/预测/污染/气象/观测渲染、个人中心保存。 |
| `static/butler.js` | 管家会话列表、发消息、展示回复。 |
| `static/admin.js` | AI 管理页对屏蔽词、知识条目的增删改查。 |
| `static/style.css` | 全站样式（登录底图、业务页底图、卡片与色带）。 |

---

## 相关非代码目录（便于对照）

| 相对路径 | 作用 |
|---|---|
| `data/raw/` | PRSA 奥体 2013–2017 原始小时表及压缩包。 |
| `data/processed/` | 限制插值与特征后的清洗表。 |
| `data/live/` | 奥体、北碚实时小时档案（入库写入处）。 |
| `data/cache/` | 镜像地球预报 JSON。 |
| `artifacts/` | 模型权重、scaler、滑窗张量、用户与对话档案。 |
| `static/logo.png` 等 | 页面图片，由 CSS/HTML 引用，不是逻辑代码。 |
| `figures/` | 预处理示意图（周期编码、滑窗）。 |
| `artifacts/predict_plot.png` | 训练/测试结果图。 |
