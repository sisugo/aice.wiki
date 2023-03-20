Welcome to the aice wiki!


미디어 선호 장르 예측 문제
고객의 미디어 시청 데이터(VOD 구매건수, 장르별 구매건수, 장르별 구매금액 등)로 미디어 선호 장르를 예측하는 문제입니다.
[유의사항]
각 문항의 답안코드는 반드시 '# 여기에 답안코드를 작성하세요' 로 표시된 cell에 작성해야 합니다.
제공된 cell을 추가/삭제하고 다른 cell에 답안코드를 작성 시 채점되지 않습니다.
본인 핸드폰번호.ipynb로 된 본 문제지를 저장하면 시험종료 시 자동 제출됩니다.
(저장방법: File > Save Notebook 또는 본 문제지 상단의 저장 아이콘 클릭)
반드시 문제에 제시된 가이드를 읽고 답안 작성하세요.
문제에 변수명이 제시된 경우 반드시 해당 변수명을 사용하세요.
자격인증 문제와 데이터는 제 3자에게 공유하거나 개인적인 용도로 사용하는 등 외부로 유출할 수 없으며 유출로 인한 책임은 응시자 본인에게 있습니다.
[ 데이터셋 설명( 데이터 파일 이름 : media_favor_genre_data.csv) ]
id: 고객ID
favor_genre: 선호 장르(예측 변수)
tot_buy_noday: 총구매일수
tot_buy_cascnt: 총구매건수
tot_buy_amt: 총구매금액
avg_buy_amt: 평균구매금액
max_buy_amt:최대구매금액
min_buy_amt: 최소구매금액
acton_sf_buy_cascnt: 액션SF 구매건수
acton_sf_buy_amt: 액션SF 구매금액
crim_thrl_buy_cascnt: 범죄스릴러 구매건수
crim_thrl_buy_amt: 범죄스릴러 구매금액
drama_buy_cascnt: 드라마 구매건수
drama_buy_amt: 드라마 구매금액
romc_melo_buy_cascnt: 로멘스멜로 구매건수
romc_melo_buy_amt: 로멘스멜로 구매금액
cmdy_buy_cascnt: 코미디 구매건수
cmdy_buy_amt: 코미디 구매금액
horr_buy_cascnt: 공포구매건수
horr_buy_amt: 공포구매금액
chdr_famly_buy_cascnt: 어린이 가족 구매건수
chdr_famly_buy_amt: 어린이 가족 구매금액
anmt_buy_cascnt: 애니메이션 구매건수
anmt_buy_amt: 애니메이션 구매금액
sex_cd: 성별 코드
age_cd: 연령 코드


1. Pandas는 데이터 분석을 위해 널리 사용되는 파이썬 라이브러리 패키지입니다.
Pandas 라이브러리를 별칭(alias) pd로 임포트하는 코드를 작성하고 실행하세요.
# 여기에 답안코드를 작성하세요.
import pandas as pd


2. seaborn은 Matplotlib을 기반으로 다양한 색상 테마와 통계용 차트 등의 기능을 추가한 시각화 패키지입니다.
seaborn 라이브러리를 설치하고 별칭 sns로 임포트하는 코드를 작성하고 실행하세요.
!pip install seaborn
# 여기에 답안코드를 작성하세요.
!pip install seaborn
import seaborn as sns
Looking in indexes: http://mirror.kakao.com/pypi/simple
Requirement already satisfied: seaborn in /usr/local/lib/python3.6/dist-packages (0.11.2)
Requirement already satisfied: pandas>=0.23 in /usr/local/lib/python3.6/dist-packages (from seaborn) (1.0.4)
Requirement already satisfied: scipy>=1.0 in /usr/local/lib/python3.6/dist-packages (from seaborn) (1.4.1)
Requirement already satisfied: numpy>=1.15 in /usr/local/lib/python3.6/dist-packages (from seaborn) (1.16.4)
Requirement already satisfied: matplotlib>=2.2 in /usr/local/lib/python3.6/dist-packages (from seaborn) (3.2.1)
Requirement already satisfied: python-dateutil>=2.6.1 in /usr/local/lib/python3.6/dist-packages (from pandas>=0.23->seaborn) (2.8.1)
Requirement already satisfied: pytz>=2017.2 in /usr/local/lib/python3.6/dist-packages (from pandas>=0.23->seaborn) (2020.1)
Requirement already satisfied: pyparsing!=2.0.4,!=2.1.2,!=2.1.6,>=2.0.1 in /usr/local/lib/python3.6/dist-packages (from matplotlib>=2.2->seaborn) (2.4.7)
Requirement already satisfied: cycler>=0.10 in /usr/local/lib/python3.6/dist-packages (from matplotlib>=2.2->seaborn) (0.10.0)
Requirement already satisfied: kiwisolver>=1.0.1 in /usr/local/lib/python3.6/dist-packages (from matplotlib>=2.2->seaborn) (1.2.0)
Requirement already satisfied: six>=1.5 in /usr/local/lib/python3.6/dist-packages (from python-dateutil>=2.6.1->pandas>=0.23->seaborn) (1.14.0)
WARNING: You are using pip version 20.1; however, version 21.2.4 is available.
You should consider upgrading via the '/usr/bin/python3 -m pip install --upgrade pip' command.


다음 문항을 풀기 전에 아래 코드를 실행해주세요.

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
​
# tensorflow 관련 라이브러리
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout


3. 모델링을 위해 분석 및 처리할 데이터 파일을 읽어오려고 합니다.
Pandas 함수로 데이터 파일을 읽어 media 변수에 할당하는 코드를 작성하세요.
media_favor_genre_data.csv 파일을 읽어 데이터 프레임 변수명 media 에 할당하세요. (.csv 파일은 본 문제/답안지와 동일한 경로에 있습니다)
# 여기에 답안코드를 작성하세요.
media = pd.read_csv('media_favor_genre_data.csv')


4.각 변수 간의 상관관계를 확인하려고 합니다.
전체 데이터간의 상관관계를 heatmap 그래프로 시각화 하세요.
seaborn을 활용하세요.
corr() 함수로 상관계수를 구하여 heatmap 그래프로 시각화 하세요.
annotation을 포함하세요.
media
# 여기에 답안코드를 작성하세요.
sns.heatmap(media.corr(), annot=True)
plt.show()
​
/usr/local/lib/python3.6/dist-packages/matplotlib/backends/backend_agg.py:214: RuntimeWarning: Glyph 8722 missing from current font.
  font.set_text(s, 0.0, flags=flags)
/usr/local/lib/python3.6/dist-packages/matplotlib/backends/backend_agg.py:183: RuntimeWarning: Glyph 8722 missing from current font.
  font.set_text(s, 0, flags=flags)



5. 선호장르별 구매 금액이 차이가 있는지 확인해보려고합니다.
favor_genre, tot_buy_amt를 활용하여 선호장르별 총구매금액에 대한 막대 그래프를 그리세요
Seaborn을 활용하세요
x축은 favor_genre, y축은 tot_buy_amt로 설정하세요.
# 여기에 답안코드를 작성하세요.
sns.barplot(data=media, x='favor_genre', y='tot_buy_amt')
plt.show()



6. 모델링 성능을 제대로 얻기 위해서는 데이터 결측치 처리가 필요합니다.
아래 가이드에 따라 결측치를 처리하세요.
먼저, 각 컬럼의 결측치를 확인하는 코드를 작성하고 실행하세요.
media 데이터프레임에서 id 컬럼은 제거하고 sex_cd 컬럼값중 under bar('_ ')를 'X'로 변경하세요
media 데이터프레임에서 age_cd 데이터의 최빈값을 구하고, age_cd 컬럼 데이터 중 under bar('_')를 age_cd의 최빈값으로 변경하세요.
# 여기에 답안코드를 작성하세요.
media.info()
media.isna().sum()
media.drop('id', axis=1, inplace=True)
media['sex_cd'].replace('_','X',inplace=True)
media['age_cd'].value_counts()
media['age_cd'].replace('_','A07',inplace=True)
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 993 entries, 0 to 992
Data columns (total 24 columns):
 #   Column                 Non-Null Count  Dtype  
---  ------                 --------------  -----  
 0   id                     993 non-null    object 
 1   favor_genre            993 non-null    object 
 2   tot_buy_noday          993 non-null    int64  
 3   tot_buy_cascnt         993 non-null    int64  
 4   tot_buy_amt            993 non-null    int64  
 5   avg_buy_amt            993 non-null    float64
 6   max_buy_amt            993 non-null    int64  
 7   min_buy_amt            993 non-null    int64  
 8   acton_sf_buy_cascnt    993 non-null    int64  
 9   acton_sf_buy_amt       993 non-null    int64  
 10  crim_thrl_buy_cascnt   993 non-null    int64  
 11  crim_thrl_buy_amt      993 non-null    int64  
 12  drama_buy_cascnt       993 non-null    int64  
 13  drama_buy_amt          993 non-null    int64  
 14  romc_melo_buy_cascnt   993 non-null    int64  
 15  romc_melo_buy_amt      993 non-null    int64  
 16  cmdy_buy_cascnt        993 non-null    int64  
 17  cmdy_buy_amt           993 non-null    int64  
 18  horr_buy_cascnt        993 non-null    int64  
 19  horr_buy_amt           993 non-null    int64  
 20  chdr_famly_buy_cascnt  993 non-null    int64  
 21  chdr_famly_buy_amt     993 non-null    int64  
 22  sex_cd                 993 non-null    object 
 23  age_cd                 993 non-null    object 
dtypes: float64(1), int64(19), object(4)
memory usage: 186.3+ KB


7. 범주형 데이터를 수치형 데이터로 변환해주는 데이터 전처리 방법 중 하나로 label encoder를 사용합니다.
Scikit-learn의 label encoder를 사용하여 범주형 데이터를 수치형 데이터로 변환하세요.
LabelEncoder 대상 컬럼 :'favor_genre'
# 여기에 답안코드를 작성하세요.
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
media['favor_genre'] = le.fit_transform(media['favor_genre'])


8. 원-핫 인코딩은 범주형 변수를 1과 0의 이진형 벡터로 변환하기 위하여 사용하는 방법입니다.
원-핫 인코딩(One-hot encoding)으로 아래 조건에 해당하는 컬럼 데이터를 변환하세요.
OneHotEncoder 대상 컬럼 :'sex_cd', 'age_cd'
# 여기에 답안코드를 작성하세요.
col_list = ['sex_cd', 'age_cd']
media = pd.get_dummies(data=media, columns=col_list, drop_first=True)


9.'favor_genre'컬럼을 Label(y)로, 나머지 컬럼을 Feature(X)로 할당한 후 훈련데이터셋과 검증데이터셋으로 분리하세요.
Scikit-learn의 train_test_split 함를 활용하세요.
X, y 데이터로부터 훈련데이터셋과 검증데이터셋을 70:30 비율로 분리하세요
데이터 분리시 y 데이터를 원래 데이터의 분포와 유사하게 추출되도록 옵션을 적용하세요.
# 여기에 답안코드를 작성하세요.
from sklearn.model_selection import train_test_split
X = media.drop('favor_genre',axis=1)
Y = media['favor_genre']
train_x, test_x, train_y, test_y = train_test_split(X, Y, test_size=0.3, stratify=Y)


10. 데이터들이 동일한 중요도로 반영되도록 하기 위해 데이터 정규화를 하려고 합니다.
StandardScaler를 사용하여 아래 조건에 따라 데이터 변수를 정규분포화, 표준화 하세요.
Scikit-learn의 StandardScaler를 사용하세요.
훈련데이터셋은 정규분포화(fit_transform)를 하세요.
검증데이터셋은 표준화(transform)를 하세요.
# 여기에 답안코드를 작성하세요.
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
​
train_x = scaler.fit_transform(train_x)
test_x = scaler.transform(test_x)


11. 일련의 예측기(분류, 회귀모델)로 부터 예측을 수집하면 가장 좋은 모델 하나보다 더 좋은 예측을 얻을 수 있습니다. 일련의 예측기를 앙상블이라고 부르며, 결정 트리의 앙상블을 랜덤 포레스트라고 합니다. 아래 하이퍼 파라미터 설정값을 적용하여 RandomForestClassifier 모델로 학습을 진행하세요.
결정트리의 개수는 30개로 설정하세요.
최대 feature 개수는 10로 설정하세요.
트리의 최대 깊이는 7로 설정하세요.
random_state는 21로 설정하세요.
# 여기에 답안코드를 작성하세요.
from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier(n_estimators=30, max_features=10, max_depth=7, random_state=21)
rfc.fit(train_x, train_y)
RandomForestClassifier(max_depth=7, max_features=10, n_estimators=30,
                       random_state=21)


12. 위 모델의 성능을 평가하려고 합니다.
y값을 예측하여 confusion matrix를 구하고 heatmap그래프로 시각화하세요.
또한, Scikit-learn의 classification report 기능을 사용하여 성능을 출력하세요.
11번 문제에서 만든 모델로 y값을 예측(predict)하여 y_pred에 저장하세요.
Confusion_matrix를 구하고 heatmap 그래프로 시각화하세요. 이때 annotation을 포함시키세요.
Scikit-learn의 classification report 기능을 사용하여 클래스별 precision, recall, f1-score를 출력하세요.
# 여기에 답안코드를 작성하세요.
y_pred = rfc.predict(test_x)

from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(test_y, y_pred)
sns.heatmap(cm, annot=True)
plt.show()

print(classification_report(test_y, y_pred))
# 여기에 답안코드를 작성하세요.
y_pred = rfc.predict(test_x)
​
from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(test_y, y_pred)
sns.heatmap(cm, annot=True)
plt.show()
​
print(classification_report(test_y, y_pred))

              precision    recall  f1-score   support

           0       0.85      0.87      0.86        90
           1       0.80      0.44      0.57         9
           2       0.80      0.80      0.80        30
           3       0.79      0.65      0.71        17
           4       0.66      0.78      0.71        27
           5       0.83      0.90      0.86        97
           6       0.89      0.67      0.76        12
           7       0.91      0.62      0.74        16

    accuracy                           0.82       298
   macro avg       0.81      0.72      0.75       298
weighted avg       0.82      0.82      0.81       298



13. 고객의 미디어 선호장르를 분류하는 딥러닝 모델을 만들려고 합니다.
아래 가이드에 따라 모델링하고 학습을 진행하세요.
Tensorflow framework를 사용하여 딥러닝 모델을 만드세요.
히든레이어(hidden layer) 3개이상으로 모델을 구성하고 과적합 방지하는 dropout을 설정하세요.
EarlyStopping 콜백으로 정해진 epoch 동안 모니터링 지표가 향상되지 않을 때 훈련을 중지하도록 설정하세요.
ModelCheckpoint 콜백으로 validation performance가 좋은 모델을 best_model.h5 파일로 저장하세요.
# 여기에 답안코드를 작성하세요.
import tensorflow 
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout,BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
​
model = Sequential()
model.add(Dense(128,activation='relu',input_shape=(37,)))
model.add(Dropout(0.2))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(8, activation='softmax'))
​
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
​
model.summary()
​
es = EarlyStopping(monitor='val_loss', mode='min', verbose=1, patience=4)
mc = ModelCheckpoint('best_model.h5', monitor='val_loss', mode='max', verbose=1, save_best_only=True)
history = model.fit(train_x, train_y, batch_size=32, epochs=30, callbacks=[es, mc], validation_data=(test_x,test_y))
​
Model: "sequential_24"
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
dense_88 (Dense)             (None, 128)               4864      
_________________________________________________________________
dropout_66 (Dropout)         (None, 128)               0         
_________________________________________________________________
dense_89 (Dense)             (None, 64)                8256      
_________________________________________________________________
dropout_67 (Dropout)         (None, 64)                0         
_________________________________________________________________
dense_90 (Dense)             (None, 64)                4160      
_________________________________________________________________
dropout_68 (Dropout)         (None, 64)                0         
_________________________________________________________________
dense_91 (Dense)             (None, 8)                 520       
=================================================================
Total params: 17,800
Trainable params: 17,800
Non-trainable params: 0
_________________________________________________________________
Epoch 1/30
22/22 [==============================] - ETA: 0s - loss: 1.8430 - accuracy: 0.3540
Epoch 00001: val_loss improved from -inf to 1.53572, saving model to best_model.h5
22/22 [==============================] - 0s 21ms/step - loss: 1.8430 - accuracy: 0.3540 - val_loss: 1.5357 - val_accuracy: 0.5000
Epoch 2/30
16/22 [====================>.........] - ETA: 0s - loss: 1.5134 - accuracy: 0.5020
Epoch 00002: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 17ms/step - loss: 1.5023 - accuracy: 0.5122 - val_loss: 1.2528 - val_accuracy: 0.6577
Epoch 3/30
18/22 [=======================>......] - ETA: 0s - loss: 1.2715 - accuracy: 0.6076
Epoch 00003: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 17ms/step - loss: 1.2620 - accuracy: 0.6058 - val_loss: 1.0256 - val_accuracy: 0.7282
Epoch 4/30
21/22 [===========================>..] - ETA: 0s - loss: 1.0627 - accuracy: 0.6682
Epoch 00004: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 15ms/step - loss: 1.0621 - accuracy: 0.6676 - val_loss: 0.9094 - val_accuracy: 0.7450
Epoch 5/30
17/22 [======================>.......] - ETA: 0s - loss: 1.0073 - accuracy: 0.6838
Epoch 00005: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 18ms/step - loss: 0.9831 - accuracy: 0.6993 - val_loss: 0.8498 - val_accuracy: 0.7383
Epoch 6/30
19/22 [========================>.....] - ETA: 0s - loss: 0.9249 - accuracy: 0.7270
Epoch 00006: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 17ms/step - loss: 0.9093 - accuracy: 0.7266 - val_loss: 0.8147 - val_accuracy: 0.7584
Epoch 7/30
19/22 [========================>.....] - ETA: 0s - loss: 0.8468 - accuracy: 0.7237
Epoch 00007: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 15ms/step - loss: 0.8299 - accuracy: 0.7396 - val_loss: 0.7934 - val_accuracy: 0.7617
Epoch 8/30
21/22 [===========================>..] - ETA: 0s - loss: 0.8228 - accuracy: 0.7574
Epoch 00008: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 15ms/step - loss: 0.8220 - accuracy: 0.7568 - val_loss: 0.7728 - val_accuracy: 0.7752
Epoch 9/30
17/22 [======================>.......] - ETA: 0s - loss: 0.7563 - accuracy: 0.7831
Epoch 00009: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 17ms/step - loss: 0.7653 - accuracy: 0.7727 - val_loss: 0.7514 - val_accuracy: 0.8054
Epoch 10/30
20/22 [==========================>...] - ETA: 0s - loss: 0.7426 - accuracy: 0.7797
Epoch 00010: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 14ms/step - loss: 0.7366 - accuracy: 0.7813 - val_loss: 0.7564 - val_accuracy: 0.7819
Epoch 11/30
16/22 [====================>.........] - ETA: 0s - loss: 0.6810 - accuracy: 0.7891
Epoch 00011: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 18ms/step - loss: 0.6752 - accuracy: 0.7928 - val_loss: 0.7421 - val_accuracy: 0.8020
Epoch 12/30
20/22 [==========================>...] - ETA: 0s - loss: 0.6607 - accuracy: 0.7984
Epoch 00012: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 14ms/step - loss: 0.6742 - accuracy: 0.7942 - val_loss: 0.7272 - val_accuracy: 0.7919
Epoch 13/30
21/22 [===========================>..] - ETA: 0s - loss: 0.6698 - accuracy: 0.7932
Epoch 00013: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 15ms/step - loss: 0.6711 - accuracy: 0.7942 - val_loss: 0.7278 - val_accuracy: 0.8121
Epoch 14/30
17/22 [======================>.......] - ETA: 0s - loss: 0.5982 - accuracy: 0.8235
Epoch 00014: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 18ms/step - loss: 0.6409 - accuracy: 0.8115 - val_loss: 0.7438 - val_accuracy: 0.7987
Epoch 15/30
19/22 [========================>.....] - ETA: 0s - loss: 0.6499 - accuracy: 0.8010
Epoch 00015: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 17ms/step - loss: 0.6536 - accuracy: 0.7957 - val_loss: 0.7322 - val_accuracy: 0.8087
Epoch 16/30
21/22 [===========================>..] - ETA: 0s - loss: 0.6070 - accuracy: 0.8304
Epoch 00016: val_loss did not improve from 1.53572
22/22 [==============================] - 0s 15ms/step - loss: 0.6084 - accuracy: 0.8288 - val_loss: 0.7542 - val_accuracy: 0.7987
Epoch 00016: early stopping


14. 위 딥러닝 모델의 성능을 평가하려고 합니다.
학습 정확도 및 손실, 검증 정확도 및 손실을 그래프로 표시하세요.
1개의 그래프에 학습 정확도 및 손실, 검증 정확도 및 손실 4가지를 모두 표시하세요.
위 4가지 각각의 범례를 'acc', 'loss', 'val_acc', 'val_loss'로 표시하세요.
그래프의 타이틀은 'Accuracy'로 표시하세요.
X축에는 'Epochs'라고 표시하고 Y축에는 'Acc'라고 표시하세요.
# 여기에 답안코드를 작성하세요.
plt.title('Accuracy')
plt.plot(history.history['accuracy'], label='acc')
plt.plot(history.history['loss'], label='loss')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.xlabel('Epochs')
plt.ylabel('Acc')
plt.show()


