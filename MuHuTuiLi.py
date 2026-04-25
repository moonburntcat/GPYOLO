import torch
import warnings
from ultralytics import YOLO


def evaluate_degradation():
    print("⏳ 正在绕过 PyTorch 2.6 安全机制，加载 DMYOLO 模型...")

    model_path = r'D:/yolov11/ultralytics-yolo11/runs/train/mix0326update-C3k2_LSKA+DSConv21-4/weights/best.pt'

    try:
        model = YOLO(model_path)
        print("✅ 模型加载成功！")
    except Exception as e:
        print(f"❌ 模型加载失败，请检查路径是否正确。错误信息: {e}")
        return

    # 定义各个等级对应的 yaml 配置文件路径
    yaml_files = {
        "Level_0": "data/level0.yaml",  # 原始清晰测试集
        "Level_1": "data/level1.yaml",
        "Level_2": "data/level2.yaml",
        "Level_3": "data/level3.yaml",
        "Level_4": "data/level4.yaml"
    }

    results_map50 = []
    level_names = []

    print("🚀 开始批量评估退化数据集...")
    for level, yaml_path in yaml_files.items():
        print(f"\n{'-' * 15} 正在评估 {level} {'-' * 15}")

        # 运行验证，设置 plots=False 节省时间
        # workers=2 可以防止多进程加载数据时偶尔出现的死锁问题
        metrics = model.val(data=yaml_path, plots=False, workers=2)

        # 提取 mAP@0.5 数据
        map50 = metrics.box.map50
        results_map50.append(map50)
        level_names.append(level)

        print(f"🎯 {level} 评估完成 -> mAP@0.5: {map50:.4f}")

    # 打印最终结果，方便你直接复制到画图代码中
    print("\n📊 最终评估结果汇总 (请复制以下数组到画图脚本中):")
    print("map50_scores =", [round(score, 4) for score in results_map50])


if __name__ == "__main__":
    evaluate_degradation()