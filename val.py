import warnings
import os

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 加载模型
    model = YOLO('3up.pt')

    # 2. 执行验证 (Validation)
    # 注意：split='test' 表示使用数据集配置文件中指定的 test 路径
    # 如果你的数据配置在 yaml 里，这里会自动寻找标签并计算 mAP
    results = model.val(
        data='data/NEU-DET.yaml',  # 必须指定你的数据集配置文件
        split='test',  # 指定使用测试集
        imgsz=640,
        device='0',
        save_json=True  # 可选：保存详细结果到 json
    )

    # 3. 提取指标
    # results.results_dict 包含了常用的所有指标
    precision = results.results_dict['metrics/precision(B)']
    map50 = results.results_dict['metrics/mAP50(B)']

    print(f"\n[结果统计] Precision: {precision:.4f}, mAP50: {map50:.4f}")

    # 4. 自动保存指标到文件
    save_path = 'test_metrics.txt'
    with open(save_path, 'w') as f:
        f.write(f"Test Results:\n")
        f.write(f"Precision: {precision}\n")
        f.write(f"mAP50: {map50}\n")

    print(f"指标已成功保存至: {os.path.abspath(save_path)}")