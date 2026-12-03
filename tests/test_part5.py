import sys
from pathlib import Path

import pytest

# Đưa thư mục src vào đường dẫn để import module
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from data_module import load_data, split_data, FEATURE_COLUMNS
from train_module import train_all
from cli import validate_features, predict_sample


# ==========================================
# 1. UNIT TEST - KIỂM TRA DỮ LIỆU
# ==========================================

def test_load_iris_dataset():
    """Kiểm tra dữ liệu Iris có đủ 150 mẫu."""
    data_path = ROOT / "data" / "bezdekIris.data"
    df = load_data(filepath=str(data_path))

    assert len(df) == 150
    assert not df.isnull().values.any()


def test_feature_columns():
    """Kiểm tra dữ liệu có đủ 4 đặc trưng."""
    assert len(FEATURE_COLUMNS) == 4


# ==========================================
# 2. UNIT TEST - KIỂM TRA ĐẦU VÀO
# ==========================================

@pytest.mark.parametrize("bad_input", [
    [5.1, 0.0, 1.4, 0.2],       # Giá trị bằng 0
    [5.1, 3.5, 1.4],            # Thiếu đặc trưng
    ["abc", 3.5, 1.4, 0.2],     # Nhập chữ
    [-1, 3.5, 1.4, 0.2],        # Giá trị âm
])

def test_validate_features_rejects_invalid_input(bad_input):
    """Dữ liệu không hợp lệ phải phát sinh ValueError."""
    with pytest.raises(ValueError):
        validate_features(bad_input)


def test_validate_features_accepts_valid_input():
    """Kiểm tra dữ liệu đầu vào hợp lệ."""
    result = validate_features([5.1, 3.5, 1.4, 0.2])
    assert result is not None


# ==========================================
# 3. SYSTEM TEST - KIỂM TRA DỰ ĐOÁN
# ==========================================

def test_iris_setosa_prediction():
    """Kiểm tra hệ thống dự đoán mẫu hoa Iris Setosa."""
    data_path = ROOT / "data" / "bezdekIris.data"
    df = load_data(filepath=str(data_path))

    X_train, X_test, y_train, y_test = split_data(df)

    models = train_all(X_train, y_train)

    sample = [5.1, 3.5, 1.4, 0.2]
    prediction = predict_sample(models, sample)

    assert prediction is not None
    assert "setosa" in str(prediction).lower()


# ==========================================
# 4. CHẠY KIỂM THỬ
# ==========================================

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
