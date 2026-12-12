# 리뷰 기반 상품 속성 추출과 추천 — 졸업프로젝트 정리

**한국어** | [日本語](README.md)

> **이 레포의 요점**
> - **담당**: Amazon 뷰티 카테고리 상품 데이터·리뷰 전처리 파이프라인 (2인 팀, 추천 앱은 팀원 담당)
> - **제출 후 재검토**: 제출본을 태그로 남긴 채, 부분 일치 오판정, 리뷰-상품 연결, brand 열 누락 등을 커밋별로 수정
> - **주요 결과**: 상품에 연결된 리뷰 1,424건 → 91,631건, 최종 CSV brand 0% → 91.0%, 제출본이 뷰티 상품 1,000건 이상을 잘못 제외하고 있었음을 확인

한양대학교 컴퓨터소프트웨어학부 졸업프로젝트
「멀티모달 상품 속성-오피니언 마이닝 및 이를 활용한 추천시스템 개발」(2025.02.03–2025.12.20, 2인)의 코드를 정리한 레포다.

- **제출 당시 상태**는 태그 [`submission-2025-12`](https://github.com/1220auto/review-attribute-mining/tree/submission-2025-12)에 그대로 남아 있다.
- **제출 이후의 수정**은 모두 별도 커밋으로 분리했다. 무엇을 왜 고쳤는지는 커밋 diff와 아래 [이후 개선](#이후-개선-2026-11) 절에서 확인할 수 있다.
- 제출 이후의 정리·수정 작업은 **AI(Claude)와 함께** 진행했다. 커밋의 `Co-Authored-By: Claude` 표시가 그 기록이다. 제출 원본 커밋(태그 `submission-2025-12`)에는 AI가 관여하지 않았다.

## 한눈에 보기

| 구분 | 내용 |
|---|---|
| 내 담당 (강동헌 · KANG Dongheon) | Amazon All_Beauty 메타·리뷰 **전처리 파이프라인**, 결과보고서 |
| 팀원 담당 (김병승) | Grocery 카테고리 속성 감성 벡터 생성, **Streamlit 추천 앱** (코드 공개 동의 받음) |
| 데이터 | [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) |
| 사용 기술 | Python, pandas, NumPy, 정규식 기반 규칙 추출 / scipy.sparse, scikit-learn, Streamlit |

정직하게 밝혀 둘 점:

- 프로젝트명의 **"멀티모달"은 구현되지 않았다.** 이미지는 앱에서 상품 사진을 표시하는 데만 쓴다.
- 전처리 노트북(All_Beauty)과 추천 앱(Grocery)은 **카테고리도 파이프라인도 달라서 서로 이어지지 않는다.** 두 결과물은 각각 독립적으로 동작한다.

## 레포 구성

```
├── preprocessing/
│   └── beauty_preprocess.ipynb   # 전처리 파이프라인 (제출 당시 파일명: Untitled7.ipynb)
├── app/
│   ├── app_sparse_final.py       # Streamlit 추천 앱
│   └── run_instructions.txt      # 제출 당시 실행 메모
├── data/README.md                # 데이터 받는 방법 (데이터 자체는 미포함)
└── docs/report_redacted.pdf      # 결과보고서 (연락처·학번만 삭제)
```

---

## 졸프 제출 버전 (2025-12-20)

### 1. 전처리 파이프라인 — `preprocessing/beauty_preprocess.ipynb`

Google Colab에서 작성한 30셀 노트북. 상품 메타와 리뷰를 정제해서, 추천에 바로 쓸 수 있는 상품 단위 점수 테이블을 만든다.

```
HF에서 로드 → 사전 필터 → 타입 정규화 → raw_text 통합·정제
→ 속성 온톨로지 + 규칙 추출 → 신뢰도 조정 → 리뷰 신호 계산 → 조인 → CSV 출력
```

| 단계 | 결과 (제출본 노트북 출력 기준) |
|---|---|
| 원본 규모 | 메타 112,590개 / 리뷰 701,528건 |
| 사용 범위 | 메타 앞 15,045개 / 리뷰 앞 12,358건 (Colab 메모리 때문에 앞에서부터 자름) |
| 사전 필터 | 15,045 → 11,307개 (3,738개, 24.8% 제거) |
| 속성 추출 | brand, product_type, target_audience, volume_ml, scent, price_num 6개 정의 |
| target_audience 개선 | hard pass 10.6% → 17.8% (1,200 → 2,007개) |
| 최종 출력 | `beauty_item_scoring_all.csv` 11,307행 |

#### 전처리 판단 근거

| 판단 | 이유 | 구현 |
|---|---|---|
| 허용/차단 키워드 사전 필터 | All_Beauty에 문신 장비·공구처럼 뷰티 추천 대상이 아닌 품목이 섞여 있음 (제거 예: 문신 기계용 플런저 바) | 허용어 1개 이상 포함 AND 차단어(tattoo, cartridge, needle 등) 미포함 |
| 가죽 컨디셔너 맥락 규칙 | "conditioner"가 헤어 제품과 가죽 관리 제품 양쪽에 쓰임 | "leather conditioner"가 있고 hair/scalp 맥락이 없으면 제외 **(제출본에서는 적용 안 됨, 아래 한계 참고)** |
| 출처별 가중치 | details > feature > title > description 순으로 신뢰 (코드 주석). **수치는 검증 없이 정한 경험적 값** | details 1.00 > feature 0.85 > title 0.75 > description 0.60 |
| 속성별 hard 임계값 | 기본 0.80에서 속성별로 손으로 조정 (brand는 0.85 → 0.80, 코드 주석). **속성별 값의 근거는 기록 없음** | brand 0.80, product_type 0.75, target_audience 0.70, scent 0.75, volume_ml 0.65, price_num 0.90 |
| 합의 보너스 | 여러 출처에서 같은 값이 나오면 신뢰도가 높음 | 2개 출처 +0.15, 3개 이상 +0.20 (상한 1.0) |
| details 직접 파싱 + fallback | 본문 키워드만으로는 target_audience를 거의 못 잡음 | details의 Skin Type / Hair Type 등 키를 직접 읽음 → hard pass 10.6% → 17.8% |
| 리뷰 신호 보정 | 리뷰 1~2건짜리 상품이 평균 별점 정렬을 왜곡함 | 베이즈 평균(α=10, μ=4.081), 윌슨 하한(95%, 별점 4 이상을 긍정), log1p 인기도, 도움됨, 데이터 내부 상대 최신성을 0.50 / 0.20 / 0.15 / 0.10 / 0.05로 가중합 (**코드 주석상 데모용 기본값**) |

### 2. 추천 앱 — `app/app_sparse_final.py` (팀원 작업)

상품 × 속성 감성 희소행렬로 코사인 유사도 추천을 하는 Streamlit 앱.

```
기준 상품 선택 → 속성 감성값 수정·추가·삭제 → L2 정규화 → 코사인 유사도 top-K → CSV 다운로드
```

- 입력 행렬: 50,000 상품 × 9,976 속성, 값이 있는 칸 426,145개 (상품당 평균 8.5개), 값 범위 -0.99 ~ 1.00
- 행렬은 팀원이 spaCy(구문 분석)와 VADER(감성 점수)로 만들었다. **생성 코드는 이 레포에 없다.**

---

## 알려진 한계 (제출 버전)

제출 이후 다시 검토하면서 찾은 문제다. 수치는 모두 제출본 노트북에 찍힌 출력이나 입력 파일에서 직접 확인했다.

**전처리**

- **리뷰가 대부분 연결되지 않았다.** 메타와 리뷰를 각각 앞에서부터 잘라서, 리뷰 12,358건 중 남은 상품에 연결된 것은 1,424건이다. 리뷰가 있는 상품은 967개(8.6%)다. 출력의 "review_signal 커버리지 100%"는 리뷰 없는 상품을 0으로 채운 결과다. → 수정 [`554d417`](https://github.com/1220auto/review-attribute-mining/commit/554d417)
- **6개 속성 중 2개가 최종 CSV에서 비어 있다.** brand는 11,307개 전부 Unknown이고 volume_ml은 0%다. price_num은 18.3%(2,072개)만 채워졌다. → brand·volume_ml 수정 [`33d9fb4`](https://github.com/1220auto/review-attribute-mining/commit/33d9fb4)
- **가죽 컨디셔너 규칙이 적용되지 않았다.** Cell 4에서 `keep_mask`를 다시 계산했지만 `meta_df`에 다시 적용하지 않았다. 같은 셀에서 차단어에 추가한 "leather" 등도 차단 판정이 끝난 뒤라 효과가 없다. 그래서 "Howard LC0008 Leather Conditioner"(B01CUPMQZE)가 최종 CSV에 남아 있다. → 수정 [`1a6e42f`](https://github.com/1220auto/review-attribute-mining/commit/1a6e42f)
- **키워드를 부분 문자열로 비교한다.** 차단어 "vice"가 "device", "service"에도 걸리고 허용어 "oil"이 "toilet"에도 걸린다. → 수정 [`a52d20a`](https://github.com/1220auto/review-attribute-mining/commit/a52d20a), 재실행 결과 판정이 바뀐 상품은 405개다(아래 표).
- 카테고리 문자열이 비어 있어 카테고리 기반 허용 규칙은 한 번도 걸리지 않았다(0.0%). 필터는 텍스트 매칭으로만 동작했다.
- Colab 전용 경로(`/content/`)를 쓰고, 셀 실행 순서에 의존한다. → 경로는 수정 [`ac22c9b`](https://github.com/1220auto/review-attribute-mining/commit/ac22c9b)
- 선행 셀 확인을 컴프리헨션 안의 `locals()`로 해서, Python 3.13 환경(현재 Colab)에서는 첫 실행부터 멈춘다. → 수정 [`13092ca`](https://github.com/1220auto/review-attribute-mining/commit/13092ca)

**추천 앱**

- 속성 9,976개 중 2,561개는 값이 하나도 없는 열이다.
- 상위 속성을 일반어가 차지한다(party가 8,790개 상품에 등장, 그다음 cake, ingredient, topper, birthday 순). 숫자 섞인 속성("100ml", "1st", "00" 등)은 544개지만 전체 값의 0.21%이고, 추천 속성 목록 상위 150개에는 없다.
- 사이드바에 디버그용 디렉터리 목록 출력이 남아 있다.

---

## 이후 개선 (2026-11~)

- [x] 제출 원본을 수정 없이 보존하고 태그 지정
- [x] 결과보고서에서 연락처·학번 삭제
- [x] 데이터 취득 방법 문서화, 데이터 미포함 (`data/README.md`)
- [x] 파일 재배치, 노트북 이름 변경 (내용 수정 없음)
- [x] Colab 전용 경로를 설정값(`BASE_DIR`)으로 분리
- [x] 가죽 컨디셔너 규칙이 실제로 적용되도록 수정 (차단어 확장은 선별 적용, 이유는 코드 주석)
- [x] 키워드 매칭을 단어 경계 기준으로 변경, 판정이 바뀐 상품 목록을 CSV로 저장
- [x] 리뷰를 남은 상품 기준으로 먼저 거른 뒤 집계하도록 수정
- [x] Python 3.13에서 선행 셀 확인이 항상 실패하던 문제 수정
- [x] brand / volume_ml이 최종 CSV에서 0%이던 원인을 찾아 수정 [`33d9fb4`](https://github.com/1220auto/review-attribute-mining/commit/33d9fb4)
- [x] 단어 경계 변경으로 빠진 뷰티 품목명 28개를 허용어에 추가 [`e05152c`](https://github.com/1220auto/review-attribute-mining/commit/e05152c)
- [x] Colab 재실행 2회, 노트북 출력 갱신 [`1801f14`](https://github.com/1220auto/review-attribute-mining/commit/1801f14) → [`afae872`](https://github.com/1220auto/review-attribute-mining/commit/afae872)
- [ ] 허용어 정밀도 개선: 2차에서 복구된 상품 표본 45개 중 11개가 경계 상품
- [ ] 라벨링한 표본으로 속성별 정밀도를 재고, 그 결과로 출처 가중치·hard 임계값·리뷰 신호 가중치를 다시 정하기 (지금 값은 검증 없이 정한 값)
- [ ] CELL 6A 브랜드 사전 구축 속도 개선: brand가 채워진 뒤 5분 이상 걸림 (브랜드 토큰마다 전체 목록을 다시 훑는 구조)
- [ ] 앱: 일반어·비속성어 필터, 디버그 출력 제거

### 재실행 결과: 제출본과 비교 (2026-11-23, Colab · Python 3.13)

| 항목 | 제출본 | 1차 재실행 [`1801f14`](https://github.com/1220auto/review-attribute-mining/commit/1801f14) | 2차 재실행 [`afae872`](https://github.com/1220auto/review-attribute-mining/commit/afae872) |
|---|---|---|---|
| 반영된 수정 | - | 가죽 규칙, 단어 경계 매칭, 리뷰 연결 | + brand·volume_ml 수정, 허용어 28개 추가 |
| 사전 필터 후 상품 수 | 11,307 (24.8% 제거) | 11,270 (25.1% 제거) | 12,402 (17.6% 제거) |
| 제거 사유 (중복 포함) | 출력 없음 | 허용어 없음 3,216 / 차단어 790 / 가죽 규칙 3 | 허용어 없음 2,050 / 차단어 790 / 가죽 규칙 3 |
| 부분 문자열 → 단어 경계로 판정이 바뀐 상품 | - | 새로 남음 190 / 새로 제외 215 | 새로 남음 203 / 새로 제외 266 |
| 남은 상품에 연결된 리뷰 | 1,424건 | 82,761건 | 91,631건 |
| 리뷰가 있는 상품 | 967개 (8.6%) | 11,270개 (100%) | 12,402개 (100%) |
| 전체 평균 별점 μ (베이즈 평균의 사전값) | 4.081 | 3.989 | 3.989 |
| target_audience hard pass | 10.6% → 17.8% (1,200 → 2,007개) | 11.0% → 18.2% (1,241 → 2,051개) | 10.2% → 16.9% (1,271 → 2,091개) |
| 최종 CSV brand | 0% | 0% | **91.0% (11,282개)** |
| 최종 CSV volume_ml | 0% | 0% | **24.4% (3,030개)** |
| 최종 CSV price_num | 18.3% (2,072개) | 18.4% (2,075개) | 18.1% (2,249개) |

**1차: 단어 경계 매칭의 효과와 부작용**
- 새로 남은 상품에는 예전에 잘못 제외되던 상품이 들어 있었다. 예: 상품명에 "service"가 들어간 샴푸(차단어 "vice"에 걸렸었음).
- 새로 제외된 215개에는 **실제 뷰티 상품도 섞여 있었다.** 예: eau de toilette 향수, 마스카라("too faced"), 헤어밴드. 예전에는 "toil**e**tte"의 oil, "too fac**ed**"의 face, "**hair**band"의 hair처럼 단어 일부가 우연히 허용어에 걸려 남아 있었다.

**2차: 원인 수정과 허용어 보강**
- **brand**: 이 데이터셋 메타에는 `brand` 열이 없어서 처음부터 비어 있었다. details의 "Brand" → `store` → details의 "Manufacturer" 순서로 채우도록 바꿨다 (Brand 9,158 / store 2,112 / Manufacturer 12 / 없음 1,120). store는 리셀러일 수 있어 신뢰도를 0.85로 낮췄다.
- **volume_ml**: CELL 8은 값을 만들지만, 바로 뒤 CELL 8 (safe)가 테이블을 다시 만들면서 펼치는 속성 목록에 volume_ml을 빠뜨려 값이 사라지고 있었다.
- **허용어 보강**: 1차에서 새로 제외된 215개의 단어 빈도를 보고 향수·메이크업·헤어 도구 품목명 28개를 추가했다. 그러자 필터 통과 상품이 1,132개 늘었다. 상품명뿐 아니라 설명 텍스트에서도 새 단어가 잡혔기 때문이다. 늘어난 상품 표본 45개 중 34개(76%)는 마스카라, 속눈썹, 아이섀도, 향수 같은 확실한 뷰티 상품이었다. 즉 **제출본 필터는 허용어에 메이크업·향수 품목명이 없어서 뷰티 상품 1,000개 이상을 잘못 버리고 있었다.** 나머지 11개는 파티용 티아라·머리띠 5, 면도 키트 2, 구강용품 2, 어린이 립 스티커 1, 향수 수집용 병 1개로, headband·brush처럼 넓은 단어가 경계 상품도 끌어들인다. 이 부분은 남은 과제다.

---

## 실행 방법

**전처리 노트북**: Google Colab에서 열고 위 셀부터 순서대로 실행한다. 데이터는 노트북이 Hugging Face에서 직접 받는다.

**추천 앱**: 입력 파일 4개를 `app/`에 두고 실행한다. 파일 설명은 [data/README.md](data/README.md)에 있다. 행렬 파일은 이 레포로 재생성할 수 없다.

```bash
pip install streamlit numpy pandas scipy scikit-learn
cd app
streamlit run app_sparse_final.py
```

## 역할 분담 (결과보고서 기준)

| 이름 | 담당 |
|---|---|
| 김병승 | 추천 알고리즘, UI |
| 강동헌 (KANG Dongheon) | 전처리, 보고서 |
