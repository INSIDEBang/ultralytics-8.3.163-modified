from ultralytics import YOLO

if __name__ == "__main__":
    # 核心修改点：
    # 1. 传入你自定义的 yaml 文件路径，构建带有 Ghost 的网络结构
    # 2. 紧接着调用 .load() 方法，把官方的预训练权重“塞”进你相同结构的网络层中
    model = YOLO("yolo11-GhostNet-SimAM.yaml").load("yolo11n.pt")

    # 开始训练
    model.train(
        data="fruit_v2.yaml",
        epochs=150,  # 提高训练上限
        patience=50,  # 搭配早停机制，防止过拟合
        imgsz=640,  # 保持标准分辨率
        batch=32,  # 锁定 batch size，稳定占用显存
        cache=False,  # 关掉内存缓存，防止两万张图撑爆内存
        workers=4,  # 开启 4 个子进程加载数据，彻底喂饱显卡
        device=0,  # 强制指定第一张显卡运行
        save_period=10,  # 每 10 轮保存一次权重，防止意外断电白跑
        name="test",
        # 数据增强参数
        fliplr=0.5,  # 水平翻转概率
        flipud=0.2,  # 垂直翻转概率
        hsv_h=0.042,  # 色调偏移
        hsv_s=0.7,  # 饱和度扰动
        hsv_v=0.4,  # 明度扰动
        degrees=15,  # 随机旋转角度范围
    )

# if __name__ == "__main__":
#     model = YOLO("yolo11n.pt")

#     model.train(
#         data="fruit_v2.yaml",
#         epochs=300,           # 提高训练上限
#         patience=50,          # 搭配早停机制，防止过拟合
#         imgsz=640,            # 保持标准分辨率
#         batch=32,             # 锁定 batch size，稳定占用显存
#         cache=False,          # 关掉内存缓存，防止两万张图撑爆内存
#         workers=4,            # 开启 4 个子进程加载数据，彻底喂饱显卡
#         device=0,             # 强制指定第一张显卡运行
#         save_period=10,       # 每 10 轮保存一次权重，防止意外断电白跑
#         name="baseline_v11n_v3",
#     )
