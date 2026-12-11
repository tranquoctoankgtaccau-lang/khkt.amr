import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AMR Mutation Predictor - KHKT",
    page_icon="🧬",
    layout="wide",
)

DEFAULT_MODEL_PATH = Path("amr_model.joblib")
DEFAULT_FEATURES_PATH = Path("amr_features.json")

SAMPLE_MUTATIONS = {
    "gyrA_S83L": {"gene": "gyrA", "drug_class": "Fluoroquinolone", "weight": 2.4, "note": "Đột biến phổ biến vùng QRDR"},
    "gyrA_D87N": {"gene": "gyrA", "drug_class": "Fluoroquinolone", "weight": 2.1, "note": "Đột biến tại gyrA liên quan kháng Fluoroquinolone"},
    "parC_S80I": {"gene": "parC", "drug_class": "Fluoroquinolone", "weight": 1.8, "note": "Thường phối hợp với gyrA tăng mức kháng"},
    "blaCTX-M-15": {"gene": "blaCTX-M", "drug_class": "Beta-lactam", "weight": 2.8, "note": "Gen ESBL phổ rộng"},
    "blaKPC-2": {"gene": "blaKPC", "drug_class": "Carbapenem", "weight": 3.2, "note": "Carbapenemase nguy cơ cao"},
    "mecA_pos": {"gene": "mecA", "drug_class": "Beta-lactam", "weight": 3.0, "note": "Mã hóa PBP2a giảm ái lực kháng sinh"},
    "rpoB_S531L": {"gene": "rpoB", "drug_class": "Rifampicin", "weight": 2.2, "note": "Đột biến vùng RRDR"},
}


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20, 20))))


@st.cache_resource
def load_model_cached(model_path_str: str, features_path_str: str):
    model = joblib.load(model_path_str)
    feature_names = None
    if features_path_str and Path(features_path_str).exists():
        with open(features_path_str, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                feature_names = data
            elif isinstance(data, dict) and "features" in data:
                feature_names = data["features"]
    return model, feature_names


def align_features(df: pd.DataFrame, feature_names: list[str] | None) -> np.ndarray:
    if feature_names:
        aligned = pd.DataFrame(0.0, index=df.index, columns=feature_names)
        for col in df.columns:
            if col in aligned.columns:
                aligned[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        return aligned.values
    return df.select_dtypes(include=[np.number]).fillna(0.0).values


def predict_probs(model, feature_names: list[str] | None, df: pd.DataFrame) -> np.ndarray:
    X = align_features(df, feature_names)
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    preds = model.predict(X)
    return np.clip(np.asarray(preds, dtype=float), 0.0, 1.0)


def predict_demo_single(selected_muts: list[str], raw_seq: str) -> tuple[float, list[dict]]:
    score = -2.2
    contributions = []
    for mut in selected_muts:
        info = SAMPLE_MUTATIONS.get(
            mut,
            {"gene": "Unknown", "drug_class": "General", "weight": 1.2, "note": "Đặc trưng đầu vào"},
        )
        score += info["weight"]
        contributions.append({
            "Đột biến / Đặc trưng": mut,
            "Gen": info["gene"],
            "Nhóm kháng sinh": info["drug_class"],
            "Đóng góp điểm": info["weight"],
            "Ghi chú": info["note"],
        })

    clean_seq = "".join(ch for ch in raw_seq.upper() if ch in {"A", "T", "G", "C"})
    if len(clean_seq) >= 12 and "ATGATGATG" in clean_seq:
        score += 0.9
        contributions.append({
            "Đột biến / Đặc trưng": "Motif_ATGATGATG",
            "Gen": "Kiểm tra chuỗi",
            "Nhóm kháng sinh": "Demo chuỗi",
            "Đóng góp điểm": 0.9,
            "Ghi chú": "Khớp đoạn motif kiểm thử",
        })

    contributions.sort(key=lambda x: x["Đóng góp điểm"], reverse=True)
    return sigmoid(score), contributions


def get_top_feature_importances(model, feature_names: list[str] | None, top_n: int = 10) -> pd.DataFrame | None:
    if not feature_names:
        return None
    if hasattr(model, "feature_importances_") and len(model.feature_importances_) == len(feature_names):
        imp = np.asarray(model.feature_importances_, dtype=float)
        df_imp = pd.DataFrame({"Đặc trưng": feature_names, "Mức quan trọng": imp})
        return df_imp.sort_values("Mức quan trọng", ascending=False).head(top_n)
    if hasattr(model, "coef_"):
        coef = np.ravel(model.coef_)
        if len(coef) == len(feature_names):
            df_imp = pd.DataFrame({
                "Đặc trưng": feature_names,
                "Trọng số (coef)": coef,
                "Độ lớn |coef|": np.abs(coef),
            })
            return df_imp.sort_values("Độ lớn |coef|", ascending=False).head(top_n).drop(columns=["Độ lớn |coef|"])
    return None


# --- SIDEBAR ---
st.sidebar.title("⚙️ Cấu hình mô hình")

loaded_model = None
loaded_features = None
using_real_model = False

if DEFAULT_MODEL_PATH.exists():
    try:
        feat_str = str(DEFAULT_FEATURES_PATH) if DEFAULT_FEATURES_PATH.exists() else ""
        loaded_model, loaded_features = load_model_cached(str(DEFAULT_MODEL_PATH), feat_str)
        using_real_model = True
        st.sidebar.success("✅ Đã tự động nạp `amr_model.joblib`")
    except Exception as e:
        st.sidebar.error(f"Lỗi nạp mô hình mặc định: {e}")

if not using_real_model:
    mode = st.sidebar.radio(
        "Chọn chế độ chạy:",
        ["Chạy thử mẫu (Demo)", "Tải file mô hình (.joblib/.pkl)"],
    )
    if mode == "Tải file mô hình (.joblib/.pkl)":
        m_file = st.sidebar.file_uploader("File mô hình (.joblib/.pkl)", type=["joblib", "pkl"])
        f_file = st.sidebar.file_uploader("File tên cột (.json, tùy chọn)", type=["json"])
        if m_file is not None:
            tmp_m = Path("/tmp/custom_amr_model.joblib")
            tmp_m.write_bytes(m_file.getvalue())
            tmp_f_str = ""
            if f_file is not None:
                tmp_f = Path("/tmp/custom_amr_features.json")
                tmp_f.write_bytes(f_file.getvalue())
                tmp_f_str = str(tmp_f)
            try:
                loaded_model, loaded_features = load_model_cached(str(tmp_m), tmp_f_str)
                using_real_model = True
                st.sidebar.success("✅ Đã nạp mô hình tải lên!")
            except Exception as e:
                st.sidebar.error(f"Không đọc được mô hình: {e}")

threshold = st.sidebar.slider("Ngưỡng phân loại Kháng", 0.1, 0.9, 0.5, 0.05)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Công cụ hỗ trợ nghiên cứu & sàng lọc đột biến liên quan kháng kháng sinh; "
    "không thay thế xét nghiệm kháng sinh đồ lâm sàng."
)

# --- HEADER ---
st.title("🧬 Nhận diện đột biến liên quan tính kháng kháng sinh")
st.caption("Ứng dụng hỗ trợ trình diễn dự án Khoa học Kỹ thuật (KHKT)")

feature_options = loaded_features if loaded_features else list(SAMPLE_MUTATIONS.keys())

tab1, tab2, tab3 = st.tabs(["🔎 Dự đoán 1 mẫu", "📂 Dự đoán hàng loạt (CSV)", "📊 Đặc trưng nổi bật"])

with tab1:
    col_l, col_r = st.columns([1.2, 1])
    with col_l:
        isolate_name = st.text_input("Tên / Mã chủng vi khuẩn", value="Isolate_01")
        default_sel = [c for c in ["gyrA_S83L", "parC_S80I"] if c in feature_options]
        selected_muts = st.multiselect(
            "Chọn đột biến / đặc trưng hiện diện ở mẫu:",
            options=feature_options,
            default=default_sel,
        )
        raw_seq = st.text_area(
            "Trình tự nucleotide / gen đích (tùy chọn)",
            height=100,
            placeholder=">sample_1\nATGCGTACGT...",
        )
        btn_single = st.button("Phân tích mẫu", type="primary")

    with col_r:
        st.subheader("Kết quả phân tích")
        if btn_single:
            if using_real_model and loaded_model is not None:
                cols = loaded_features if loaded_features else feature_options
                row_df = pd.DataFrame({c: [1.0 if c in selected_muts else 0.0] for c in cols})
                prob = float(predict_probs(loaded_model, loaded_features, row_df)[0])
                pred_label = "KHÁNG (Resistant)" if prob >= threshold else "NHẠY (Susceptible)"

                st.metric(f"Xác suất kháng — {isolate_name}", f"{prob * 100:.1f}%")
                st.progress(min(max(prob, 0.0), 1.0))
                if prob >= threshold:
                    st.warning(f"Dự đoán (ngưỡng {threshold:.2f}): **{pred_label}**")
                else:
                    st.success(f"Dự đoán (ngưỡng {threshold:.2f}): **{pred_label}**")

                if selected_muts:
                    st.write("Các đặc trưng đang bật (= 1) cho mẫu này:", ", ".join(selected_muts))
            else:
                prob, contribs = predict_demo_single(selected_muts, raw_seq)
                pred_label = "NGUY CƠ KHÁNG CAO (Resistant)" if prob >= threshold else "NHẠY / NGUY CƠ THẤP (Susceptible)"
                st.metric(f"Xác suất kháng (Demo) — {isolate_name}", f"{prob * 100:.1f}%")
                st.progress(min(max(prob, 0.0), 1.0))
                if prob >= threshold:
                    st.warning(f"Dự đoán (ngưỡng {threshold:.2f}): **{pred_label}**")
                else:
                    st.success(f"Dự đoán (ngưỡng {threshold:.2f}): **{pred_label}**")
                if contribs:
                    st.dataframe(pd.DataFrame(contribs), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Dự đoán hàng loạt từ file CSV")
    sample_cols = feature_options[:5] if len(feature_options) >= 5 else feature_options
    demo_batch = {"sample_id": ["Isolate_A", "Isolate_B", "Isolate_C"]}
    for idx, col_name in enumerate(sample_cols):
        demo_batch[col_name] = [1 if idx == 0 else 0, 0, 1 if idx in (0, 1) else 0]
    template_df = pd.DataFrame(demo_batch)

    st.download_button(
        "⬇️ Tải file CSV mẫu",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_input.csv",
        mime="text/csv",
    )

    csv_file = st.file_uploader("Tải file CSV đầu vào", type=["csv"])
    if csv_file is not None:
        df_in = pd.read_csv(csv_file)
        st.dataframe(df_in.head(), use_container_width=True, hide_index=True)

        if st.button("Chạy dự đoán hàng loạt", type="primary"):
            if using_real_model and loaded_model is not None:
                probs = predict_probs(loaded_model, loaded_features, df_in)
            else:
                probs = np.array([
                    predict_demo_single(
                        [c for c in SAMPLE_MUTATIONS if c in df_in.columns and pd.to_numeric(r[c], errors="coerce") > 0],
                        "",
                    )[0]
                    for _, r in df_in.iterrows()
                ])

            res_df = df_in.copy()
            res_df["xac_suat_khang"] = np.round(probs, 4)
            res_df["du_doan"] = np.where(probs >= threshold, "Resistant", "Susceptible")
            st.success("Đã hoàn tất dự đoán!")
            st.dataframe(res_df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Tải kết quả CSV",
                data=res_df.to_csv(index=False).encode("utf-8"),
                file_name="amr_results.csv",
                mime="text/csv",
            )

with tab3:
    st.subheader("Top đặc trưng / đột biến được mô hình ưu tiên")
    if using_real_model and loaded_model is not None:
        imp_df = get_top_feature_importances(loaded_model, loaded_features, top_n=10)
        if imp_df is not None and not imp_df.empty:
            st.dataframe(imp_df, use_container_width=True, hide_index=True)
            st.bar_chart(imp_df.set_index("Đặc trưng"))
        else:
            st.info("Loại mô hình này không có sẵn `feature_importances_` hoặc `coef_` trực tiếp; bạn có thể xuất thêm bảng SHAP từ notebook để dán vào báo cáo KHKT.")
    else:
        st.info("Khi đặt `amr_model.joblib` và `amr_features.json` cùng thư mục `app.py`, tab này sẽ tự hiển thị top đặc trưng của mô hình thật.")
