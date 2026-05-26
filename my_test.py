from ultralytics import YOLO

def evaluate_model():
    # 1. 加载训练好的模型权重
    # 请将这里的路径替换为你实际训练完生成的 best.pt 的路径，例如 'runs/detect/train/weights/best.pt'
    model = YOLO(r"C:\Users\INSIDEBang\Projects\FruitRecognition\YOLOv11n_GhostNet_SimAM.pt") 

    # 2. 在测试集上进行验证评估
    # data: 指定你的数据集配置 yaml 文件
    # split: 指定为 'test'，这样模型会在 test 目录下的图片上进行评估（前提是 yaml 中配置了 test 路径）
    print("开始在测试集上评估模型...")
    metrics = model.val(
        data='fruit_v3.yaml', 
        split='test',
        project='runs/val',  # 实验数据保存的主目录
        name='test_results'  # 本次测试保存的子目录名
    )

    # 3. 获取并打印实验指标数据
    print("\n--- 实验评估结果 ---")
    print(f"Precision     : {metrics.box.mp:.4f}")
    print(f"Recall        : {metrics.box.mr:.4f}")
    print(f"mAP@0.5       : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95  : {metrics.box.map:.4f}")
    
    print(f"\n测试结果已保存至: {metrics.save_dir}")

if __name__ == '__main__':
    evaluate_model()
