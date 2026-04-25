from ultralytics import YOLO
import pandas as pd
import numpy as np

# 严格按照 yaml 文件中 0-21 的顺序排列
ORDERED_CLASSES = [
    "A1", "A2", "B1", "C1", "C3", "D2", "E4", "F4",
    "D4", "G4", "H4", "I4", "J4", "K4", "F5", "K6",
    "F6", "E6", "E1", "K1", "D6", "F7"
]


def evaluate_test_set_ap(model_path, data_yaml):
    """运行验证并提取测试集中每个类别的 AP@50"""
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, split='test', plots=False)

    class_indices = metrics.box.ap_class_index
    ap50_array = metrics.box.ap50

    results = {}
    for idx, ap in zip(class_indices, ap50_array):
        if idx < len(ORDERED_CLASSES):
            name = ORDERED_CLASSES[idx]
            results[name] = round(ap * 100, 2)
    return results


if __name__ == "__main__":
    yaml_path = "data/NEU-DET.yaml"  # 请确保该 yaml 中配置了 test: 路径

    print("Evaluating baseline (without ATFL) on Test Set...")
    ap_without_atfl = evaluate_test_set_ap("11s.pt", yaml_path)

    print("\nEvaluating improved model (with ATFL) on Test Set...")
    ap_with_atfl = evaluate_test_set_ap("3up.pt", yaml_path)

    # 实例数量字典
    instance_counts = {
        "A1": 5738, "A2": 339, "B1": 42, "C1": 131,
        "C3": 55, "D2": 131, "E4": 131, "F4": 74,
        "D4": 116, "G4": 55, "H4": 12, "I4": 31,
        "J4": 21, "K4": 21, "F5": 47, "K6": 28,
        "F6": 51, "E6": 25, "E1": 242, "K1": 51,
        "D6": 28, "F7": 34
    }

    # 初始化分组容器
    groups = {
        "Head (>120)": {"base": [], "atfl": []},
        "Mid (40-120)": {"base": [], "atfl": []},
        "Tail (<40)": {"base": [], "atfl": []}
    }

    # 将类别的 AP 分配到对应的组中
    for cls_name, count in instance_counts.items():
        base_ap = ap_without_atfl.get(cls_name, 0.0)
        improved_ap = ap_with_atfl.get(cls_name, 0.0)

        if count > 120:
            groups["Head (>120)"]["base"].append(base_ap)
            groups["Head (>120)"]["atfl"].append(improved_ap)
        elif 40 <= count <= 120:
            groups["Mid (40-120)"]["base"].append(base_ap)
            groups["Mid (40-120)"]["atfl"].append(improved_ap)
        else:
            groups["Tail (<40)"]["base"].append(base_ap)
            groups["Tail (<40)"]["atfl"].append(improved_ap)

    # 计算各组的平均 mAP
    summary_data = []
    for group_name, ap_dict in groups.items():
        mean_base = np.mean(ap_dict["base"]) if ap_dict["base"] else 0.0
        mean_atfl = np.mean(ap_dict["atfl"]) if ap_dict["atfl"] else 0.0
        gain = mean_atfl - mean_base
        summary_data.append([group_name, round(mean_base, 2), round(mean_atfl, 2), round(gain, 2)])

    # 计算 Overall mAP (所有类别的平均)
    all_base = [ap for cls, ap in ap_without_atfl.items()]
    all_atfl = [ap for cls, ap in ap_with_atfl.items()]
    overall_base = np.mean(all_base) if all_base else 0.0
    overall_atfl = np.mean(all_atfl) if all_atfl else 0.0
    summary_data.append(["Overall (All Classes)", round(overall_base, 2), round(overall_atfl, 2),
                         round(overall_atfl - overall_base, 2)])

    # 生成 DataFrame
    df = pd.DataFrame(summary_data, columns=["Group", "mAP_Baseline", "mAP_GPYOLO", "Gain"])

    print("\n--- Grouped mAP Comparison (Head / Mid / Tail) ---")
    print(df)

    df.to_csv("grouped_atfl_results.csv", index=False)
    print("\n结果已保存至 grouped_atfl_results.csv")