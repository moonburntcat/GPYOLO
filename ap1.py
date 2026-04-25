from ultralytics import YOLO
import pandas as pd
import numpy as np


def evaluate_per_class_ap(model_path, data_yaml):
    """运行验证并提取每个类别的 AP@50"""
    model = YOLO(model_path)
    # 运行验证集评估
    metrics = model.val(data=data_yaml, split='test', plots=False)

    # 提取类别索引和对应的 AP@50
    class_indices = metrics.box.ap_class_index
    ap50_array = metrics.box.ap50
    class_names = model.names

    # 构造成字典
    results = {}
    for idx, ap in zip(class_indices, ap50_array):
        name = class_names[idx]
        results[name] = round(ap * 100, 2)

    return results


if __name__ == "__main__":
    yaml_path = "data/NEU-DET.yaml"  # 替换为你的验证集配置文件

    # 1. 跑没有 ATFL 的模型
    print("Evaluating GPYOLO (without ATFL)...")
    ap_without_atfl = evaluate_per_class_ap("11s.pt", yaml_path)

    # 2. 跑完整的 GPYOLO
    print("Evaluating full GPYOLO (with ATFL)...")
    ap_with_atfl = evaluate_per_class_ap("3up.pt", yaml_path)

    # 3. 整合数据 (你可以在这里手动填入你真实数据集中各类的图片数量)
    # 这里以部分示意数据为例，你需要补全你的 22 个类别
    instance_counts = {
        '''
        "healthy Miichthys Miiuy": 5738,
        "sick Miichthys Miiuy": 339,
        "healthy Yellowtail": 42,
        "healthy Brown Croaker": 131,
        "sick Brown Croaker-EUS": 55,
        "sick Salmon-Infected": 131,
        "sick Crap-Bacterial diseases": 131,
        "sick Goldfish-Bacterial diseases": 74,
        "sick salmon-Bacterial diseases": 116,
        "sick Tilapia-Bacterial diseases": 55,
        "sick Colisa lalia-Bacterial diseases": 12,
        "sick Snapper-Bacterial disease": 31,
        "sick Selenotoca multifasciata-Bacterial disease": 21,
        "sick Crucian-Bacterial disease": 21,
        "sick Goldfish-Fungal diseases": 47,
        "sick Crucian-Parasitic diseases": 28,
        "sick Goldfish-Parasitic diseases": 51,
        "sick carp-Parasitic diseases": 25,
        "healthy Carp": 242,
        "healthy Crucian": 51,
        "sick salmon-Parasitic diseases": 28,
        "sick Goldfish-Viral diseases White tail disease": 34,
        '''
        "A1": 5738,
        "A2": 339,
        "B1": 42,
        "C1": 131,
        "C3": 55,
        "D2": 131,
        "E4": 131,
        "F4": 74,
        "D4": 116,
        "G4": 55,
        "H4": 12,
        "I4": 31,
        "J4": 21,
        "K4": 21,
        "F5": 47,
        "K6": 28,
        "F6": 51,
        "E6": 25,
        "E1": 242,
        "K1": 51,
        "D6": 28,
        "F7": 34,
    }

    # 构建 DataFrame 并计算增量
    data = []
    for cls_name, count in instance_counts.items():
        base_ap = ap_without_atfl.get(cls_name, 0)
        improved_ap = ap_with_atfl.get(cls_name, 0)
        gain = improved_ap - base_ap
        data.append([cls_name, count, base_ap, improved_ap, round(gain, 2)])

    df = pd.DataFrame(data, columns=["Class", "Instances", "AP_w/o_ATFL", "AP_with_ATFL", "AP_Gain"])

    # 必须按照样本数量降序排列，这是展示长尾效应的核心
    df = df.sort_values(by="Instances", ascending=False).reset_index(drop=True)

    print("\n--- Per-class AP Comparison ---")
    print(df)
    df.to_csv("atfl_ablation_results.csv", index=False)