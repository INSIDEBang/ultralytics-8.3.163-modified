from ultralytics import YOLO

# if __name__ == "__main__":
#     # 核心修改点：
#     # 1. 传入你自定义的 yaml 文件路径，构建带有 EMA 的网络结构
#     # 2. 紧接着调用 .load() 方法，把官方的预训练权重“塞”进你相同结构的网络层中
#     model = YOLO("yolo11n.pt")
    
#     # 开始训练
#     model.train(
#         data="fruit_init.yaml",
#         epochs=50,            # 【修改】：小样本快速实验，50轮足够看清趋势了
#         fraction=0.1,         # 【核心新增】：只随机使用 10% 的训练集数据！
#         patience=50,          # 搭配早停机制，防止过拟合
#         imgsz=640,            # 保持标准分辨率
#         batch=32,             # 锁定 batch size，稳定占用显存
#         cache=False,          # 关掉内存缓存，防止两万张图撑爆内存
#         workers=4,            # 开启 4 个子进程加载数据，彻底喂饱显卡
#         device=0,             # 强制指定第一张显卡运行
#         save_period=10,       # 每 10 轮保存一次权重，防止意外断电白跑
#         name="v11n_fraction10", # 建议改个名字，标记这是10%的数据跑的
#     )

if __name__ == "__main__":
    # 核心修改点：
    # 1. 传入你自定义的 yaml 文件路径，构建带有 EMA 的网络结构
    # 2. 紧接着调用 .load() 方法，把官方的预训练权重“塞”进你相同结构的网络层中
    model = YOLO("yolo11-EMA.yaml").load("yolo11n.pt")
    
    # 开始训练
    model.train(
        data="fruit_init.yaml",
        epochs=50,            # 【修改】：小样本快速实验，50轮足够看清趋势了
        fraction=0.1,         # 【核心新增】：只随机使用 10% 的训练集数据！
        patience=50,          # 搭配早停机制，防止过拟合
        imgsz=640,            # 保持标准分辨率
        batch=32,             # 锁定 batch size，稳定占用显存
        cache=False,          # 关掉内存缓存，防止两万张图撑爆内存
        workers=4,            # 开启 4 个子进程加载数据，彻底喂饱显卡
        device=0,             # 强制指定第一张显卡运行
        save_period=10,       # 每 10 轮保存一次权重，防止意外断电白跑
        name="v11n_EMA_fraction10", # 建议改个名字，标记这是10%的数据跑的
    )