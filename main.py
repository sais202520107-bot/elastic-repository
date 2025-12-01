import streamlit as st
import pandas as pd
import numpy as np

# 파일 이름 (업로드된 파일 이름과 동일하게 설정)
FILE_NAME = "fitness data.xlsx - KS_NFA_FTNESS_MESURE_ITEM_MESUR.csv"

def load_data(file_path):
    """CSV 파일을 Pandas DataFrame으로 로드합니다."""
    try:
        # 파일 로드 시 인코딩 문제 해결을 위해 'cp949' 또는 'euc-kr' 시도
        try:
            df = pd.read_csv(file_path, encoding='cp949')
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding='euc-kr')

        # 첫 번째 행을 컬럼 헤더로 사용하도록 명시
        # 불필요한 공백 제거
        df.columns = df.columns.str.strip()
        return df
    except FileNotFoundError:
        st.error(f"⚠️ 파일을 찾을 수 없습니다: {file_path}")
        return None
    except Exception as e:
        st.error(f"⚠️ 데이터 로딩 중 오류 발생: {e}")
        return None

def find_extreme_correlations(df):
    """가장 높은 양의 상관관계와 가장 낮은 음의 상관관계를 찾습니다."""
    # 수치형 데이터만 선택
    numeric_df = df.select_dtypes(include=np.number)
    
    # 상관관계 행렬 계산 (피어슨 상관계수)
    corr_matrix = numeric_df.corr()
    
    # 자기 자신과의 상관관계 (1)와 중복된 쌍 제거를 위해 상삼각 행렬만 사용
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    # 결과를 시리즈로 변환
    corr_series = upper.stack().sort_values(ascending=False)
    
    # 가장 높은 양의 상관관계
    max_corr_pair = corr_series.head(1)
    
    # 가장 낮은 음의 상관관계
    min_corr_pair = corr_series.tail(1)
    
    return max_corr_pair, min_corr_pair

def display_correlation_result(title, pair_series):
    """상관관계 결과를 깔끔하게 표시합니다."""
    if not pair_series.empty:
        (feature1, feature2), correlation = pair_series.index[0], pair_series.iloc[0]
        
        st.markdown(f"### {title}")
        st.metric(label=f"상관계수 ({feature1} & {feature2})", value=f"{correlation:.4f}")
        
        # 결과 테이블 표시
        result_df = pd.DataFrame({
            "특성 1": [feature1],
            "특성 2": [feature2],
            "상관계수": [f"{correlation:.4f}"]
        })
        st.dataframe(result_df, hide_index=True)
        
        # 해석
        if "가장 높은 양의" in title:
            st.info(f"✨ **{feature1}**과(와) **{feature2}**은(는) 서로 **정비례** 관계에 있습니다. 한 값이 증가하면 다른 값도 증가하는 경향이 매우 강합니다.")
        elif "가장 낮은 음의" in title:
            st.warning(f"💥 **{feature1}**과(와) **{feature2}**은(는) 서로 **반비례** 관계에 있습니다. 한 값이 증가하면 다른 값은 감소하는 경향이 매우 강합니다.")
    else:
        st.info(f"🔍 {title}를 찾을 수 없습니다. 데이터에 충분한 수치형 변수가 있는지 확인해주세요.")

# --- Streamlit 앱 본문 시작 ---
st.title("📊 피트니스 데이터 상관관계 분석기")
st.markdown("업로드된 피트니스 데이터를 기반으로 가장 강한 양의/음의 상관관계를 분석합니다.")

# 데이터 로드
df = load_data(FILE_NAME)

if df is not None:
    st.success(f"✅ 데이터 로딩 성공! 총 {len(df)}개의 행과 {len(df.columns)}개의 열을 확인했습니다.")
    
    st.subheader("데이터 미리보기")
    st.dataframe(df.head())

    max_corr_pair, min_corr_pair = find_extreme_correlations(df)
    
    st.markdown("---")
    
    # 버튼 섹션
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📈 가장 높은 양의 상관관계 보기", help="상관 계수가 1에 가장 가까운 두 변수를 확인합니다."):
            display_correlation_result("가장 높은 양의 상관관계", max_corr_pair)
            
    with col2:
        if st.button("📉 가장 낮은 음의 상관관계 보기", help="상관 계수가 -1에 가장 가까운 두 변수를 확인합니다."):
            display_correlation_result("가장 낮은 음의 상관관계", min_corr_pair)
            
    st.markdown("---")
