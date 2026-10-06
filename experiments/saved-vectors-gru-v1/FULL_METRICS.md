# Полные сохранённые метрики saved-vectors-gru-v1

Числа перенесены из неизменённого result.json, без новой оценки моделей и пересчёта метрик. Независимый POST воспроизвёл эти значения и CI. Полная точность — в result.json; здесь шесть знаков после запятой.

Logloss и Brier: меньше лучше; AUROC (площадь ROC), AP и balanced_accuracy: больше лучше. balanced_accuracy — среднее sensitivity и specificity при пороге 0.5. Это не обычная accuracy (ACC): ACC не была объявлена и не сохранена, её значение здесь не выдумывается.

Pooled family: 72 семейства, вероятность — среднее вероятностей случаев внутри семейства. Pooled row: 426 случаев. Mean-fold: арифметическое среднее десяти отдельных fold-метрик, не замена pooled-метрике. Для семейных CI resampling выполняется по 72 семействам, не по 426 перефразам.

## Первичная агрегация: pooled family

| Модель | logloss | AUROC | AP | Brier | balanced_accuracy |
|---|---:|---:|---:|---:|---:|
| metadata_alone | 0.649067 | 0.656636 | 0.643948 | 0.222966 | 0.569444 |
| metadata_plus_phase | 0.602728 | 0.709877 | 0.634310 | 0.209332 | 0.680556 |
| anchors_alone | 0.672642 | 0.659722 | 0.613737 | 0.237524 | 0.597222 |
| anchors_plus_phase | 0.624313 | 0.709877 | 0.627242 | 0.215121 | 0.625000 |
| sparse_alone | 0.712468 | 0.601080 | 0.580953 | 0.253511 | 0.625000 |
| sparse_plus_phase | 0.629551 | 0.696759 | 0.632955 | 0.218801 | 0.652778 |
| both_alone | 0.683383 | 0.616512 | 0.575648 | 0.244453 | 0.583333 |
| raw_h_mlp | 0.613912 | 0.696759 | 0.616990 | 0.212723 | 0.694444 |
| old_length | 0.650518 | 0.679012 | 0.627328 | 0.229111 | 0.611111 |
| rich_counts | 0.665208 | 0.645062 | 0.599728 | 0.235798 | 0.569444 |

## Pooled row

| Модель | logloss | AUROC | AP | Brier | balanced_accuracy |
|---|---:|---:|---:|---:|---:|
| metadata_alone | 0.669756 | 0.656784 | 0.617717 | 0.227463 | 0.576160 |
| metadata_plus_phase | 0.603662 | 0.713369 | 0.615849 | 0.209678 | 0.686035 |
| anchors_alone | 0.682551 | 0.653962 | 0.598008 | 0.242003 | 0.605423 |
| anchors_plus_phase | 0.624022 | 0.713590 | 0.620004 | 0.214801 | 0.638554 |
| sparse_alone | 0.718417 | 0.605819 | 0.584330 | 0.254930 | 0.590940 |
| sparse_plus_phase | 0.629085 | 0.699967 | 0.624297 | 0.218380 | 0.641409 |
| both_alone | 0.685722 | 0.616202 | 0.547425 | 0.244650 | 0.600992 |
| raw_h_mlp | 0.613955 | 0.701488 | 0.604159 | 0.212841 | 0.688802 |
| old_length | 0.656466 | 0.668842 | 0.614567 | 0.231564 | 0.635523 |
| rich_counts | 0.674249 | 0.639325 | 0.584099 | 0.239233 | 0.574617 |

## Среднее folds: family

| Модель | logloss | AUROC | AP | Brier | balanced_accuracy |
|---|---:|---:|---:|---:|---:|
| metadata_alone | 0.646475 | 0.629167 | 0.725913 | 0.222749 | 0.570833 |
| metadata_plus_phase | 0.602552 | 0.683333 | 0.711111 | 0.209452 | 0.683333 |
| anchors_alone | 0.673988 | 0.625000 | 0.686389 | 0.238068 | 0.591667 |
| anchors_plus_phase | 0.623453 | 0.687500 | 0.697917 | 0.215225 | 0.637500 |
| sparse_alone | 0.713726 | 0.625000 | 0.673552 | 0.253974 | 0.620833 |
| sparse_plus_phase | 0.629602 | 0.675000 | 0.683333 | 0.219101 | 0.658333 |
| both_alone | 0.684170 | 0.670833 | 0.711250 | 0.244892 | 0.591667 |
| raw_h_mlp | 0.614430 | 0.652083 | 0.670000 | 0.213046 | 0.704167 |
| old_length | 0.650122 | 0.647917 | 0.719821 | 0.228928 | 0.604167 |
| rich_counts | 0.663867 | 0.666667 | 0.715238 | 0.235278 | 0.562500 |

## Среднее folds: row

| Модель | logloss | AUROC | AP | Brier | balanced_accuracy |
|---|---:|---:|---:|---:|---:|
| metadata_alone | 0.664961 | 0.642660 | 0.661172 | 0.226911 | 0.573345 |
| metadata_plus_phase | 0.602616 | 0.694705 | 0.657433 | 0.209438 | 0.684227 |
| anchors_alone | 0.684841 | 0.631296 | 0.621394 | 0.242950 | 0.593832 |
| anchors_plus_phase | 0.622267 | 0.700658 | 0.651489 | 0.214568 | 0.646310 |
| sparse_alone | 0.718975 | 0.633600 | 0.613225 | 0.255112 | 0.584607 |
| sparse_plus_phase | 0.628105 | 0.691051 | 0.642951 | 0.218243 | 0.643623 |
| both_alone | 0.687183 | 0.663950 | 0.624542 | 0.245307 | 0.604517 |
| raw_h_mlp | 0.613416 | 0.678566 | 0.633602 | 0.212715 | 0.693762 |
| old_length | 0.655037 | 0.652090 | 0.659700 | 0.230907 | 0.632251 |
| rich_counts | 0.671375 | 0.645809 | 0.650690 | 0.238040 | 0.571140 |

## Условные 95% bootstrap CI pooled family

10000 family draws; fixed OOF и выполненный подбор фиксированы. Поправки на множественные сравнения нет. Эти CI не включают неопределённость повторного обучения/выбора метода или зависимости через перекрывающиеся train folds.

| Модель | Метрика | Точка | Нижняя граница | Верхняя граница |
|---|---|---:|---:|---:|
| metadata_alone | logloss | 0.649067 | 0.547251 | 0.780058 |
| metadata_alone | AUROC | 0.656636 | 0.525861 | 0.777610 |
| metadata_alone | AP | 0.643948 | 0.496471 | 0.813818 |
| metadata_alone | Brier | 0.222966 | 0.187225 | 0.261544 |
| metadata_alone | balanced_accuracy | 0.569444 | 0.454440 | 0.681467 |
| metadata_plus_phase | logloss | 0.602728 | 0.501286 | 0.712734 |
| metadata_plus_phase | AUROC | 0.709877 | 0.582751 | 0.825952 |
| metadata_plus_phase | AP | 0.634310 | 0.492647 | 0.817653 |
| metadata_plus_phase | Brier | 0.209332 | 0.166687 | 0.254929 |
| metadata_plus_phase | balanced_accuracy | 0.680556 | 0.571042 | 0.783282 |
| anchors_alone | logloss | 0.672642 | 0.570351 | 0.784421 |
| anchors_alone | AUROC | 0.659722 | 0.529127 | 0.784429 |
| anchors_alone | AP | 0.613737 | 0.468896 | 0.788704 |
| anchors_alone | Brier | 0.237524 | 0.194008 | 0.283562 |
| anchors_alone | balanced_accuracy | 0.597222 | 0.484556 | 0.708497 |
| anchors_plus_phase | logloss | 0.624313 | 0.522590 | 0.739656 |
| anchors_plus_phase | AUROC | 0.709877 | 0.583591 | 0.827030 |
| anchors_plus_phase | AP | 0.627242 | 0.486803 | 0.811409 |
| anchors_plus_phase | Brier | 0.215121 | 0.174999 | 0.258699 |
| anchors_plus_phase | balanced_accuracy | 0.625000 | 0.510622 | 0.735526 |
| sparse_alone | logloss | 0.712468 | 0.611070 | 0.820800 |
| sparse_alone | AUROC | 0.601080 | 0.468721 | 0.730710 |
| sparse_alone | AP | 0.580953 | 0.439606 | 0.763869 |
| sparse_alone | Brier | 0.253511 | 0.210851 | 0.297889 |
| sparse_alone | balanced_accuracy | 0.625000 | 0.513889 | 0.733205 |
| sparse_plus_phase | logloss | 0.629551 | 0.534719 | 0.735541 |
| sparse_plus_phase | AUROC | 0.696759 | 0.567210 | 0.815587 |
| sparse_plus_phase | AP | 0.632955 | 0.488385 | 0.806408 |
| sparse_plus_phase | Brier | 0.218801 | 0.179588 | 0.261646 |
| sparse_plus_phase | balanced_accuracy | 0.652778 | 0.540922 | 0.759290 |
| both_alone | logloss | 0.683383 | 0.603193 | 0.765970 |
| both_alone | AUROC | 0.616512 | 0.482512 | 0.745241 |
| both_alone | AP | 0.575648 | 0.434063 | 0.750973 |
| both_alone | Brier | 0.244453 | 0.208529 | 0.281144 |
| both_alone | balanced_accuracy | 0.583333 | 0.470102 | 0.694444 |
| raw_h_mlp | logloss | 0.613912 | 0.533797 | 0.701406 |
| raw_h_mlp | AUROC | 0.696759 | 0.567130 | 0.815893 |
| raw_h_mlp | AP | 0.616990 | 0.476287 | 0.802887 |
| raw_h_mlp | Brier | 0.212723 | 0.177247 | 0.251014 |
| raw_h_mlp | balanced_accuracy | 0.694444 | 0.589411 | 0.794987 |
| old_length | logloss | 0.650518 | 0.587206 | 0.716724 |
| old_length | AUROC | 0.679012 | 0.547598 | 0.801859 |
| old_length | AP | 0.627328 | 0.477119 | 0.804760 |
| old_length | Brier | 0.229111 | 0.199949 | 0.259611 |
| old_length | balanced_accuracy | 0.611111 | 0.498811 | 0.721452 |
| rich_counts | logloss | 0.665208 | 0.589601 | 0.745328 |
| rich_counts | AUROC | 0.645062 | 0.511719 | 0.772377 |
| rich_counts | AP | 0.599728 | 0.452575 | 0.777395 |
| rich_counts | Brier | 0.235798 | 0.201487 | 0.271301 |
| rich_counts | balanced_accuracy | 0.569444 | 0.455985 | 0.682042 |

## Все парные сравнения по семействам

Delta = первая модель минус baseline. Для logloss/Brier отрицательная delta означает меньшую потерю; для AUROC/AP/BA положительная delta означает большую метрику. 26 сравнений, по пять сохранённых метрик; номинальные CI не скорректированы за multiplicity.

| Модель | Baseline | Метрика | Delta | Нижняя 95% CI | Верхняя 95% CI |
|---|---|---|---:|---:|---:|
| metadata_alone | raw_h_mlp | logloss | 0.035155 | -0.044395 | 0.125758 |
| metadata_alone | raw_h_mlp | AUROC | -0.040123 | -0.149164 | 0.064959 |
| metadata_alone | raw_h_mlp | AP | 0.026958 | -0.074153 | 0.125494 |
| metadata_alone | raw_h_mlp | Brier | 0.010244 | -0.019298 | 0.039517 |
| metadata_alone | raw_h_mlp | balanced_accuracy | -0.125000 | -0.240260 | -0.012500 |
| metadata_alone | old_length | logloss | -0.001451 | -0.072827 | 0.094529 |
| metadata_alone | old_length | AUROC | -0.022377 | -0.107036 | 0.057740 |
| metadata_alone | old_length | AP | 0.016620 | -0.076896 | 0.123631 |
| metadata_alone | old_length | Brier | -0.006145 | -0.028889 | 0.017780 |
| metadata_alone | old_length | balanced_accuracy | -0.041667 | -0.143632 | 0.056138 |
| metadata_alone | rich_counts | logloss | -0.016141 | -0.080882 | 0.066041 |
| metadata_alone | rich_counts | AUROC | 0.011574 | -0.062693 | 0.085650 |
| metadata_alone | rich_counts | AP | 0.044220 | -0.037901 | 0.149969 |
| metadata_alone | rich_counts | Brier | -0.012831 | -0.034052 | 0.008454 |
| metadata_alone | rich_counts | balanced_accuracy | 0.000000 | -0.093250 | 0.089783 |
| metadata_plus_phase | raw_h_mlp | logloss | -0.011184 | -0.045445 | 0.023599 |
| metadata_plus_phase | raw_h_mlp | AUROC | 0.013117 | -0.027778 | 0.055471 |
| metadata_plus_phase | raw_h_mlp | AP | 0.017320 | -0.028484 | 0.067657 |
| metadata_plus_phase | raw_h_mlp | Brier | -0.003390 | -0.017802 | 0.011037 |
| metadata_plus_phase | raw_h_mlp | balanced_accuracy | -0.013889 | -0.074471 | 0.045666 |
| metadata_plus_phase | old_length | logloss | -0.047790 | -0.125729 | 0.032956 |
| metadata_plus_phase | old_length | AUROC | 0.030864 | -0.068383 | 0.129819 |
| metadata_plus_phase | old_length | AP | 0.006982 | -0.088691 | 0.120309 |
| metadata_plus_phase | old_length | Brier | -0.019779 | -0.052896 | 0.014456 |
| metadata_plus_phase | old_length | balanced_accuracy | 0.069444 | -0.048387 | 0.182663 |
| metadata_plus_phase | rich_counts | logloss | -0.062480 | -0.130530 | 0.010106 |
| metadata_plus_phase | rich_counts | AUROC | 0.064815 | -0.024396 | 0.158930 |
| metadata_plus_phase | rich_counts | AP | 0.034582 | -0.052013 | 0.142549 |
| metadata_plus_phase | rich_counts | Brier | -0.026465 | -0.056391 | 0.004713 |
| metadata_plus_phase | rich_counts | balanced_accuracy | 0.111111 | 0.006250 | 0.217761 |
| anchors_alone | raw_h_mlp | logloss | 0.058730 | -0.034101 | 0.159222 |
| anchors_alone | raw_h_mlp | AUROC | -0.037037 | -0.147619 | 0.069930 |
| anchors_alone | raw_h_mlp | AP | -0.003253 | -0.111546 | 0.087333 |
| anchors_alone | raw_h_mlp | Brier | 0.024801 | -0.015263 | 0.066157 |
| anchors_alone | raw_h_mlp | balanced_accuracy | -0.097222 | -0.222136 | 0.025532 |
| anchors_alone | old_length | logloss | 0.022124 | -0.080852 | 0.132014 |
| anchors_alone | old_length | AUROC | -0.019290 | -0.162079 | 0.123543 |
| anchors_alone | old_length | AP | -0.013591 | -0.163905 | 0.131247 |
| anchors_alone | old_length | Brier | 0.008412 | -0.035876 | 0.055505 |
| anchors_alone | old_length | balanced_accuracy | -0.013889 | -0.145244 | 0.115481 |
| anchors_alone | rich_counts | logloss | 0.007434 | -0.096117 | 0.116357 |
| anchors_alone | rich_counts | AUROC | 0.014660 | -0.116878 | 0.150004 |
| anchors_alone | rich_counts | AP | 0.014010 | -0.122606 | 0.153170 |
| anchors_alone | rich_counts | Brier | 0.001726 | -0.043042 | 0.048451 |
| anchors_alone | rich_counts | balanced_accuracy | 0.027778 | -0.097222 | 0.155573 |
| anchors_alone | metadata_alone | logloss | 0.023575 | -0.101011 | 0.141479 |
| anchors_alone | metadata_alone | AUROC | 0.003086 | -0.122780 | 0.129763 |
| anchors_alone | metadata_alone | AP | -0.030210 | -0.163751 | 0.092209 |
| anchors_alone | metadata_alone | Brier | 0.014557 | -0.027414 | 0.057674 |
| anchors_alone | metadata_alone | balanced_accuracy | 0.027778 | -0.095246 | 0.154209 |
| anchors_plus_phase | raw_h_mlp | logloss | 0.010401 | -0.029018 | 0.052971 |
| anchors_plus_phase | raw_h_mlp | AUROC | 0.013117 | -0.028136 | 0.058824 |
| anchors_plus_phase | raw_h_mlp | AP | 0.010252 | -0.029731 | 0.055126 |
| anchors_plus_phase | raw_h_mlp | Brier | 0.002398 | -0.011913 | 0.017041 |
| anchors_plus_phase | raw_h_mlp | balanced_accuracy | -0.069444 | -0.138889 | -0.004662 |
| anchors_plus_phase | old_length | logloss | -0.026205 | -0.106457 | 0.058320 |
| anchors_plus_phase | old_length | AUROC | 0.030864 | -0.075085 | 0.139844 |
| anchors_plus_phase | old_length | AP | -0.000086 | -0.099625 | 0.114989 |
| anchors_plus_phase | old_length | Brier | -0.013991 | -0.046289 | 0.018951 |
| anchors_plus_phase | old_length | balanced_accuracy | 0.013889 | -0.114292 | 0.143750 |
| anchors_plus_phase | rich_counts | logloss | -0.040895 | -0.114323 | 0.037506 |
| anchors_plus_phase | rich_counts | AUROC | 0.064815 | -0.037155 | 0.169505 |
| anchors_plus_phase | rich_counts | AP | 0.027515 | -0.065078 | 0.140772 |
| anchors_plus_phase | rich_counts | Brier | -0.020677 | -0.050726 | 0.011067 |
| anchors_plus_phase | rich_counts | balanced_accuracy | 0.055556 | -0.065625 | 0.175015 |
| anchors_plus_phase | metadata_plus_phase | logloss | 0.021585 | -0.019054 | 0.060631 |
| anchors_plus_phase | metadata_plus_phase | AUROC | 0.000000 | -0.049536 | 0.054826 |
| anchors_plus_phase | metadata_plus_phase | AP | -0.007068 | -0.058531 | 0.048769 |
| anchors_plus_phase | metadata_plus_phase | Brier | 0.005788 | -0.011464 | 0.022105 |
| anchors_plus_phase | metadata_plus_phase | balanced_accuracy | -0.055556 | -0.133786 | 0.017247 |
| sparse_alone | raw_h_mlp | logloss | 0.098555 | -0.007582 | 0.207741 |
| sparse_alone | raw_h_mlp | AUROC | -0.095679 | -0.228169 | 0.039382 |
| sparse_alone | raw_h_mlp | AP | -0.036037 | -0.164890 | 0.092597 |
| sparse_alone | raw_h_mlp | Brier | 0.040789 | -0.004463 | 0.086400 |
| sparse_alone | raw_h_mlp | balanced_accuracy | -0.069444 | -0.201286 | 0.064866 |
| sparse_alone | old_length | logloss | 0.061950 | -0.043301 | 0.178112 |
| sparse_alone | old_length | AUROC | -0.077932 | -0.236300 | 0.081853 |
| sparse_alone | old_length | AP | -0.046375 | -0.190484 | 0.106527 |
| sparse_alone | old_length | Brier | 0.024400 | -0.020963 | 0.072858 |
| sparse_alone | old_length | balanced_accuracy | 0.013889 | -0.139610 | 0.164498 |
| sparse_alone | rich_counts | logloss | 0.047260 | -0.064213 | 0.170030 |
| sparse_alone | rich_counts | AUROC | -0.043981 | -0.198081 | 0.110340 |
| sparse_alone | rich_counts | AP | -0.018774 | -0.157249 | 0.134071 |
| sparse_alone | rich_counts | Brier | 0.017714 | -0.029917 | 0.068739 |
| sparse_alone | rich_counts | balanced_accuracy | 0.055556 | -0.083333 | 0.197621 |
| sparse_alone | metadata_alone | logloss | 0.063401 | -0.073494 | 0.197437 |
| sparse_alone | metadata_alone | AUROC | -0.055556 | -0.207034 | 0.097306 |
| sparse_alone | metadata_alone | AP | -0.062994 | -0.198860 | 0.076266 |
| sparse_alone | metadata_alone | Brier | 0.030545 | -0.017690 | 0.081253 |
| sparse_alone | metadata_alone | balanced_accuracy | 0.055556 | -0.094406 | 0.201636 |
| sparse_plus_phase | raw_h_mlp | logloss | 0.015638 | -0.014662 | 0.048855 |
| sparse_plus_phase | raw_h_mlp | AUROC | 0.000000 | -0.034618 | 0.036980 |
| sparse_plus_phase | raw_h_mlp | AP | 0.015965 | -0.028782 | 0.052344 |
| sparse_plus_phase | raw_h_mlp | Brier | 0.006078 | -0.005664 | 0.018889 |
| sparse_plus_phase | raw_h_mlp | balanced_accuracy | -0.041667 | -0.103448 | 0.014706 |
| sparse_plus_phase | old_length | logloss | -0.020967 | -0.095804 | 0.057704 |
| sparse_plus_phase | old_length | AUROC | 0.017747 | -0.086726 | 0.123438 |
| sparse_plus_phase | old_length | AP | 0.005628 | -0.099587 | 0.111649 |
| sparse_plus_phase | old_length | Brier | -0.010310 | -0.041678 | 0.022471 |
| sparse_plus_phase | old_length | balanced_accuracy | 0.041667 | -0.083403 | 0.166409 |
| sparse_plus_phase | rich_counts | logloss | -0.035657 | -0.103844 | 0.037845 |
| sparse_plus_phase | rich_counts | AUROC | 0.051698 | -0.045713 | 0.150620 |
| sparse_plus_phase | rich_counts | AP | 0.033228 | -0.065558 | 0.134149 |
| sparse_plus_phase | rich_counts | Brier | -0.016997 | -0.046745 | 0.014917 |
| sparse_plus_phase | rich_counts | balanced_accuracy | 0.083333 | -0.036192 | 0.200000 |
| sparse_plus_phase | metadata_plus_phase | logloss | 0.026823 | -0.003226 | 0.056239 |
| sparse_plus_phase | metadata_plus_phase | AUROC | -0.013117 | -0.051282 | 0.026418 |
| sparse_plus_phase | metadata_plus_phase | AP | -0.001354 | -0.056359 | 0.039405 |
| sparse_plus_phase | metadata_plus_phase | Brier | 0.009469 | -0.003733 | 0.022286 |
| sparse_plus_phase | metadata_plus_phase | balanced_accuracy | -0.027778 | -0.096875 | 0.037301 |
| both_alone | raw_h_mlp | logloss | 0.069471 | 0.002882 | 0.140619 |
| both_alone | raw_h_mlp | AUROC | -0.080247 | -0.188859 | 0.019306 |
| both_alone | raw_h_mlp | AP | -0.041342 | -0.151510 | 0.043739 |
| both_alone | raw_h_mlp | Brier | 0.031730 | 0.002475 | 0.063374 |
| both_alone | raw_h_mlp | balanced_accuracy | -0.111111 | -0.227384 | 0.004662 |
| both_alone | old_length | logloss | 0.032865 | -0.042948 | 0.115924 |
| both_alone | old_length | AUROC | -0.062500 | -0.198413 | 0.067665 |
| both_alone | old_length | AP | -0.051680 | -0.169154 | 0.056021 |
| both_alone | old_length | Brier | 0.015341 | -0.019470 | 0.053102 |
| both_alone | old_length | balanced_accuracy | -0.027778 | -0.157121 | 0.102564 |
| both_alone | rich_counts | logloss | 0.018175 | -0.061581 | 0.103333 |
| both_alone | rich_counts | AUROC | -0.028549 | -0.161393 | 0.100386 |
| both_alone | rich_counts | AP | -0.024080 | -0.129372 | 0.077828 |
| both_alone | rich_counts | Brier | 0.008655 | -0.027392 | 0.046994 |
| both_alone | rich_counts | balanced_accuracy | 0.013889 | -0.109363 | 0.134750 |
| both_alone | metadata_alone | logloss | 0.034316 | -0.077909 | 0.134241 |
| both_alone | metadata_alone | AUROC | -0.040123 | -0.171431 | 0.088584 |
| both_alone | metadata_alone | AP | -0.068300 | -0.195723 | 0.038353 |
| both_alone | metadata_alone | Brier | 0.021486 | -0.013837 | 0.058802 |
| both_alone | metadata_alone | balanced_accuracy | 0.013889 | -0.103704 | 0.133360 |

## Каждый outer fold

Число случаев и семейств — размер тестовой части соответствующего fold. Приведены все фактически сохранённые family и row метрики каждого endpoint и prior baseline.

| Модель | Fold | Единица | n | logloss | AUROC | AP | Brier | balanced_accuracy |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| metadata_alone | 1 | family | 8 | 0.573822 | 0.687500 | 0.792857 | 0.203968 | 0.500000 |
| metadata_alone | 1 | row | 48 | 0.592493 | 0.706597 | 0.774608 | 0.210065 | 0.562500 |
| metadata_alone | 2 | family | 8 | 0.905770 | 0.687500 | 0.645833 | 0.257144 | 0.625000 |
| metadata_alone | 2 | row | 48 | 1.015047 | 0.618056 | 0.532767 | 0.268498 | 0.645833 |
| metadata_alone | 3 | family | 7 | 0.519683 | 0.916667 | 0.916667 | 0.167134 | 0.875000 |
| metadata_alone | 3 | row | 40 | 0.524705 | 0.864450 | 0.779951 | 0.172367 | 0.789003 |
| metadata_alone | 4 | family | 7 | 0.700818 | 0.500000 | 0.642857 | 0.253684 | 0.583333 |
| metadata_alone | 4 | row | 42 | 0.712310 | 0.509259 | 0.496688 | 0.257928 | 0.520833 |
| metadata_alone | 5 | family | 7 | 0.755979 | 0.250000 | 0.383333 | 0.289676 | 0.291667 |
| metadata_alone | 5 | row | 42 | 0.768011 | 0.331019 | 0.337645 | 0.293550 | 0.340278 |
| metadata_alone | 6 | family | 7 | 0.561370 | 0.750000 | 0.755556 | 0.199291 | 0.583333 |
| metadata_alone | 6 | row | 42 | 0.580747 | 0.761574 | 0.729045 | 0.204017 | 0.604167 |
| metadata_alone | 7 | family | 7 | 0.646483 | 0.583333 | 0.733333 | 0.233870 | 0.416667 |
| metadata_alone | 7 | row | 38 | 0.640845 | 0.550000 | 0.618113 | 0.232418 | 0.472222 |
| metadata_alone | 8 | family | 7 | 0.648798 | 0.416667 | 0.684524 | 0.229992 | 0.583333 |
| metadata_alone | 8 | row | 42 | 0.652294 | 0.574074 | 0.731552 | 0.231847 | 0.506944 |
| metadata_alone | 9 | family | 7 | 0.525769 | 0.833333 | 0.887500 | 0.172036 | 0.708333 |
| metadata_alone | 9 | row | 42 | 0.530949 | 0.849537 | 0.881580 | 0.175364 | 0.729167 |
| metadata_alone | 10 | family | 7 | 0.626255 | 0.666667 | 0.816667 | 0.220699 | 0.541667 |
| metadata_alone | 10 | row | 42 | 0.632210 | 0.662037 | 0.729775 | 0.223052 | 0.562500 |
| metadata_plus_phase | 1 | family | 8 | 0.550998 | 0.687500 | 0.733333 | 0.193769 | 0.625000 |
| metadata_plus_phase | 1 | row | 48 | 0.554594 | 0.690972 | 0.608793 | 0.195395 | 0.666667 |
| metadata_plus_phase | 2 | family | 8 | 0.666773 | 0.562500 | 0.566667 | 0.216501 | 0.750000 |
| metadata_plus_phase | 2 | row | 48 | 0.668283 | 0.553819 | 0.488960 | 0.217628 | 0.750000 |
| metadata_plus_phase | 3 | family | 7 | 0.513128 | 0.833333 | 0.805556 | 0.166864 | 0.875000 |
| metadata_plus_phase | 3 | row | 40 | 0.501073 | 0.828645 | 0.699071 | 0.161866 | 0.847826 |
| metadata_plus_phase | 4 | family | 7 | 0.608920 | 0.666667 | 0.588889 | 0.209368 | 0.708333 |
| metadata_plus_phase | 4 | row | 42 | 0.613000 | 0.689815 | 0.521865 | 0.211350 | 0.736111 |
| metadata_plus_phase | 5 | family | 7 | 0.672438 | 0.333333 | 0.411111 | 0.249119 | 0.625000 |
| metadata_plus_phase | 5 | row | 42 | 0.674187 | 0.405093 | 0.362835 | 0.249846 | 0.597222 |
| metadata_plus_phase | 6 | family | 7 | 0.569019 | 0.750000 | 0.755556 | 0.197095 | 0.666667 |
| metadata_plus_phase | 6 | row | 42 | 0.573435 | 0.805556 | 0.765485 | 0.199640 | 0.645833 |
| metadata_plus_phase | 7 | family | 7 | 0.589881 | 0.916667 | 0.950000 | 0.208611 | 0.625000 |
| metadata_plus_phase | 7 | row | 38 | 0.568447 | 0.908333 | 0.923784 | 0.198898 | 0.675000 |
| metadata_plus_phase | 8 | family | 7 | 0.507141 | 0.833333 | 0.887500 | 0.165229 | 0.833333 |
| metadata_plus_phase | 8 | row | 42 | 0.511496 | 0.821759 | 0.865148 | 0.168150 | 0.756944 |
| metadata_plus_phase | 9 | family | 7 | 0.620067 | 0.750000 | 0.804167 | 0.220352 | 0.583333 |
| metadata_plus_phase | 9 | row | 42 | 0.627877 | 0.791667 | 0.816019 | 0.222282 | 0.625000 |
| metadata_plus_phase | 10 | family | 7 | 0.727156 | 0.500000 | 0.608333 | 0.267616 | 0.541667 |
| metadata_plus_phase | 10 | row | 42 | 0.733767 | 0.451389 | 0.522369 | 0.269321 | 0.541667 |
| anchors_alone | 1 | family | 8 | 0.560677 | 0.687500 | 0.733333 | 0.190497 | 0.750000 |
| anchors_alone | 1 | row | 48 | 0.582172 | 0.727431 | 0.674759 | 0.200674 | 0.708333 |
| anchors_alone | 2 | family | 8 | 0.690407 | 0.562500 | 0.566667 | 0.246436 | 0.625000 |
| anchors_alone | 2 | row | 48 | 0.718989 | 0.536458 | 0.485472 | 0.262595 | 0.583333 |
| anchors_alone | 3 | family | 7 | 0.641994 | 0.666667 | 0.722222 | 0.226680 | 0.583333 |
| anchors_alone | 3 | row | 40 | 0.655046 | 0.682864 | 0.687915 | 0.233714 | 0.554987 |
| anchors_alone | 4 | family | 7 | 0.746893 | 0.416667 | 0.466667 | 0.273889 | 0.541667 |
| anchors_alone | 4 | row | 42 | 0.750287 | 0.469907 | 0.407741 | 0.274733 | 0.541667 |
| anchors_alone | 5 | family | 7 | 0.689037 | 0.416667 | 0.466667 | 0.248038 | 0.416667 |
| anchors_alone | 5 | row | 42 | 0.691312 | 0.495370 | 0.447245 | 0.249177 | 0.513889 |
| anchors_alone | 6 | family | 7 | 0.671323 | 0.833333 | 0.866667 | 0.217414 | 0.666667 |
| anchors_alone | 6 | row | 42 | 0.737398 | 0.789352 | 0.759973 | 0.242417 | 0.645833 |
| anchors_alone | 7 | family | 7 | 0.893484 | 0.500000 | 0.608333 | 0.339827 | 0.333333 |
| anchors_alone | 7 | row | 38 | 0.840911 | 0.544444 | 0.528578 | 0.314520 | 0.383333 |
| anchors_alone | 8 | family | 7 | 0.602388 | 0.833333 | 0.916667 | 0.205974 | 0.750000 |
| anchors_alone | 8 | row | 42 | 0.618485 | 0.807870 | 0.871825 | 0.214079 | 0.729167 |
| anchors_alone | 9 | family | 7 | 0.508152 | 0.916667 | 0.950000 | 0.161005 | 0.833333 |
| anchors_alone | 9 | row | 42 | 0.515703 | 0.858796 | 0.861757 | 0.165683 | 0.819444 |
| anchors_alone | 10 | family | 7 | 0.735524 | 0.416667 | 0.566667 | 0.270923 | 0.416667 |
| anchors_alone | 10 | row | 42 | 0.738111 | 0.400463 | 0.488673 | 0.271907 | 0.458333 |
| anchors_plus_phase | 1 | family | 8 | 0.566000 | 0.625000 | 0.608333 | 0.197403 | 0.625000 |
| anchors_plus_phase | 1 | row | 48 | 0.568488 | 0.689236 | 0.595822 | 0.198700 | 0.604167 |
| anchors_plus_phase | 2 | family | 8 | 0.742838 | 0.500000 | 0.525000 | 0.225538 | 0.750000 |
| anchors_plus_phase | 2 | row | 48 | 0.746574 | 0.572917 | 0.504343 | 0.226328 | 0.750000 |
| anchors_plus_phase | 3 | family | 7 | 0.552305 | 0.750000 | 0.638889 | 0.183347 | 0.875000 |
| anchors_plus_phase | 3 | row | 40 | 0.540600 | 0.785166 | 0.587996 | 0.178159 | 0.847826 |
| anchors_plus_phase | 4 | family | 7 | 0.668878 | 0.666667 | 0.588889 | 0.237529 | 0.583333 |
| anchors_plus_phase | 4 | row | 42 | 0.669860 | 0.657407 | 0.498552 | 0.238089 | 0.631944 |
| anchors_plus_phase | 5 | family | 7 | 0.640507 | 0.500000 | 0.500000 | 0.228794 | 0.458333 |
| anchors_plus_phase | 5 | row | 42 | 0.641309 | 0.525463 | 0.423999 | 0.229209 | 0.520833 |
| anchors_plus_phase | 6 | family | 7 | 0.565965 | 0.750000 | 0.755556 | 0.191879 | 0.708333 |
| anchors_plus_phase | 6 | row | 42 | 0.569681 | 0.798611 | 0.771436 | 0.194185 | 0.645833 |
| anchors_plus_phase | 7 | family | 7 | 0.610915 | 1.000000 | 1.000000 | 0.215331 | 0.625000 |
| anchors_plus_phase | 7 | row | 38 | 0.581999 | 0.908333 | 0.912608 | 0.201858 | 0.650000 |
| anchors_plus_phase | 8 | family | 7 | 0.521021 | 0.916667 | 0.950000 | 0.175517 | 0.750000 |
| anchors_plus_phase | 8 | row | 42 | 0.528239 | 0.858796 | 0.899096 | 0.179709 | 0.743056 |
| anchors_plus_phase | 9 | family | 7 | 0.629167 | 0.833333 | 0.887500 | 0.223536 | 0.583333 |
| anchors_plus_phase | 9 | row | 42 | 0.635017 | 0.817130 | 0.838386 | 0.224856 | 0.652778 |
| anchors_plus_phase | 10 | family | 7 | 0.736931 | 0.333333 | 0.525000 | 0.273375 | 0.416667 |
| anchors_plus_phase | 10 | row | 42 | 0.740908 | 0.393519 | 0.482648 | 0.274592 | 0.416667 |
| sparse_alone | 1 | family | 8 | 0.662216 | 0.625000 | 0.608333 | 0.234644 | 0.625000 |
| sparse_alone | 1 | row | 48 | 0.662616 | 0.652778 | 0.617959 | 0.234894 | 0.625000 |
| sparse_alone | 2 | family | 8 | 0.674668 | 0.625000 | 0.622024 | 0.240018 | 0.625000 |
| sparse_alone | 2 | row | 48 | 0.701461 | 0.614583 | 0.578898 | 0.253135 | 0.604167 |
| sparse_alone | 3 | family | 7 | 0.624912 | 0.750000 | 0.638889 | 0.216728 | 0.750000 |
| sparse_alone | 3 | row | 40 | 0.619974 | 0.815857 | 0.627145 | 0.214318 | 0.739130 |
| sparse_alone | 4 | family | 7 | 0.680074 | 0.500000 | 0.531746 | 0.243487 | 0.541667 |
| sparse_alone | 4 | row | 42 | 0.682335 | 0.562500 | 0.467800 | 0.244333 | 0.513889 |
| sparse_alone | 5 | family | 7 | 0.783350 | 0.333333 | 0.442857 | 0.283419 | 0.541667 |
| sparse_alone | 5 | row | 42 | 0.789151 | 0.386574 | 0.400915 | 0.285858 | 0.534722 |
| sparse_alone | 6 | family | 7 | 0.685741 | 0.750000 | 0.833333 | 0.245786 | 0.500000 |
| sparse_alone | 6 | row | 42 | 0.688456 | 0.648148 | 0.598285 | 0.247033 | 0.500000 |
| sparse_alone | 7 | family | 7 | 0.748947 | 0.666667 | 0.679167 | 0.276300 | 0.583333 |
| sparse_alone | 7 | row | 38 | 0.717059 | 0.655556 | 0.575423 | 0.261553 | 0.558333 |
| sparse_alone | 8 | family | 7 | 0.612061 | 0.666667 | 0.770833 | 0.211679 | 0.708333 |
| sparse_alone | 8 | row | 42 | 0.617009 | 0.675926 | 0.707576 | 0.214207 | 0.583333 |
| sparse_alone | 9 | family | 7 | 0.584967 | 0.833333 | 0.916667 | 0.195086 | 0.875000 |
| sparse_alone | 9 | row | 42 | 0.586884 | 0.828704 | 0.909898 | 0.196375 | 0.812500 |
| sparse_alone | 10 | family | 7 | 1.080320 | 0.500000 | 0.691667 | 0.392590 | 0.458333 |
| sparse_alone | 10 | row | 42 | 1.124805 | 0.495370 | 0.648355 | 0.399409 | 0.375000 |
| sparse_plus_phase | 1 | family | 8 | 0.561433 | 0.625000 | 0.608333 | 0.195055 | 0.625000 |
| sparse_plus_phase | 1 | row | 48 | 0.563650 | 0.692708 | 0.601859 | 0.196227 | 0.604167 |
| sparse_plus_phase | 2 | family | 8 | 0.694098 | 0.625000 | 0.691667 | 0.221558 | 0.750000 |
| sparse_plus_phase | 2 | row | 48 | 0.695737 | 0.642361 | 0.656694 | 0.222658 | 0.750000 |
| sparse_plus_phase | 3 | family | 7 | 0.550710 | 0.750000 | 0.638889 | 0.183290 | 0.875000 |
| sparse_plus_phase | 3 | row | 40 | 0.538711 | 0.785166 | 0.587996 | 0.177935 | 0.869565 |
| sparse_plus_phase | 4 | family | 7 | 0.676287 | 0.666667 | 0.588889 | 0.240810 | 0.583333 |
| sparse_plus_phase | 4 | row | 42 | 0.677231 | 0.662037 | 0.501187 | 0.241326 | 0.638889 |
| sparse_plus_phase | 5 | family | 7 | 0.642820 | 0.500000 | 0.500000 | 0.229793 | 0.458333 |
| sparse_plus_phase | 5 | row | 42 | 0.643454 | 0.506944 | 0.444611 | 0.230121 | 0.479167 |
| sparse_plus_phase | 6 | family | 7 | 0.565837 | 0.750000 | 0.755556 | 0.191515 | 0.708333 |
| sparse_plus_phase | 6 | row | 42 | 0.569377 | 0.798611 | 0.773899 | 0.193679 | 0.673611 |
| sparse_plus_phase | 7 | family | 7 | 0.599514 | 1.000000 | 1.000000 | 0.209584 | 0.625000 |
| sparse_plus_phase | 7 | row | 38 | 0.573152 | 0.908333 | 0.912608 | 0.197368 | 0.650000 |
| sparse_plus_phase | 8 | family | 7 | 0.581957 | 0.666667 | 0.679167 | 0.196808 | 0.833333 |
| sparse_plus_phase | 8 | row | 42 | 0.583291 | 0.689815 | 0.661041 | 0.197629 | 0.729167 |
| sparse_plus_phase | 9 | family | 7 | 0.637997 | 0.750000 | 0.804167 | 0.225339 | 0.708333 |
| sparse_plus_phase | 9 | row | 42 | 0.643353 | 0.763889 | 0.726604 | 0.226563 | 0.645833 |
| sparse_plus_phase | 10 | family | 7 | 0.785362 | 0.416667 | 0.566667 | 0.297257 | 0.416667 |
| sparse_plus_phase | 10 | row | 42 | 0.793093 | 0.460648 | 0.563008 | 0.298922 | 0.395833 |
| both_alone | 1 | family | 8 | 0.641438 | 0.750000 | 0.816667 | 0.224720 | 0.625000 |
| both_alone | 1 | row | 48 | 0.641937 | 0.734375 | 0.730910 | 0.225041 | 0.625000 |
| both_alone | 2 | family | 8 | 0.670233 | 0.625000 | 0.691667 | 0.233443 | 0.750000 |
| both_alone | 2 | row | 48 | 0.671902 | 0.588542 | 0.560649 | 0.234260 | 0.750000 |
| both_alone | 3 | family | 7 | 0.649550 | 0.750000 | 0.638889 | 0.226598 | 0.750000 |
| both_alone | 3 | row | 40 | 0.639948 | 0.769821 | 0.584102 | 0.222464 | 0.717391 |
| both_alone | 4 | family | 7 | 0.667124 | 0.750000 | 0.638889 | 0.235997 | 0.708333 |
| both_alone | 4 | row | 42 | 0.669098 | 0.655093 | 0.506282 | 0.237078 | 0.680556 |
| both_alone | 5 | family | 7 | 0.743302 | 0.250000 | 0.383333 | 0.274986 | 0.125000 |
| both_alone | 5 | row | 42 | 0.747100 | 0.331019 | 0.339945 | 0.276652 | 0.395833 |
| both_alone | 6 | family | 7 | 0.551244 | 0.833333 | 0.805556 | 0.183892 | 0.708333 |
| both_alone | 6 | row | 42 | 0.560109 | 0.835648 | 0.721404 | 0.188392 | 0.687500 |
| both_alone | 7 | family | 7 | 0.788178 | 0.666667 | 0.679167 | 0.291627 | 0.458333 |
| both_alone | 7 | row | 38 | 0.775628 | 0.697222 | 0.607135 | 0.279741 | 0.508333 |
| both_alone | 8 | family | 7 | 0.735767 | 0.666667 | 0.816667 | 0.274087 | 0.500000 |
| both_alone | 8 | row | 42 | 0.765719 | 0.666667 | 0.703865 | 0.283764 | 0.506944 |
| both_alone | 9 | family | 7 | 0.626321 | 0.916667 | 0.950000 | 0.217243 | 0.875000 |
| both_alone | 9 | row | 42 | 0.626920 | 0.877315 | 0.905967 | 0.217571 | 0.715278 |
| both_alone | 10 | family | 7 | 0.768544 | 0.500000 | 0.691667 | 0.286327 | 0.416667 |
| both_alone | 10 | row | 42 | 0.773470 | 0.483796 | 0.585166 | 0.288106 | 0.458333 |
| raw_h_mlp | 1 | family | 8 | 0.548097 | 0.687500 | 0.733333 | 0.190171 | 0.625000 |
| raw_h_mlp | 1 | row | 48 | 0.550342 | 0.720486 | 0.710476 | 0.191307 | 0.666667 |
| raw_h_mlp | 2 | family | 8 | 0.643522 | 0.500000 | 0.525000 | 0.212623 | 0.750000 |
| raw_h_mlp | 2 | row | 48 | 0.644387 | 0.505208 | 0.465287 | 0.213364 | 0.750000 |
| raw_h_mlp | 3 | family | 7 | 0.557525 | 0.750000 | 0.638889 | 0.185171 | 0.875000 |
| raw_h_mlp | 3 | row | 40 | 0.547330 | 0.792839 | 0.605643 | 0.180553 | 0.869565 |
| raw_h_mlp | 4 | family | 7 | 0.675735 | 0.666667 | 0.588889 | 0.240121 | 0.750000 |
| raw_h_mlp | 4 | row | 42 | 0.676967 | 0.689815 | 0.522062 | 0.240785 | 0.701389 |
| raw_h_mlp | 5 | family | 7 | 0.657647 | 0.500000 | 0.500000 | 0.234910 | 0.625000 |
| raw_h_mlp | 5 | row | 42 | 0.657948 | 0.500000 | 0.412987 | 0.235079 | 0.625000 |
| raw_h_mlp | 6 | family | 7 | 0.552873 | 0.750000 | 0.755556 | 0.185781 | 0.708333 |
| raw_h_mlp | 6 | row | 42 | 0.557064 | 0.805556 | 0.772266 | 0.188317 | 0.673611 |
| raw_h_mlp | 7 | family | 7 | 0.555645 | 0.916667 | 0.950000 | 0.190567 | 0.750000 |
| raw_h_mlp | 7 | row | 38 | 0.540856 | 0.908333 | 0.921700 | 0.184244 | 0.700000 |
| raw_h_mlp | 8 | family | 7 | 0.612579 | 0.666667 | 0.679167 | 0.210785 | 0.833333 |
| raw_h_mlp | 8 | row | 42 | 0.613574 | 0.655093 | 0.608882 | 0.211360 | 0.784722 |
| raw_h_mlp | 9 | family | 7 | 0.637979 | 0.750000 | 0.804167 | 0.226993 | 0.583333 |
| raw_h_mlp | 9 | row | 42 | 0.640698 | 0.793981 | 0.819572 | 0.227863 | 0.604167 |
| raw_h_mlp | 10 | family | 7 | 0.702693 | 0.333333 | 0.525000 | 0.253341 | 0.541667 |
| raw_h_mlp | 10 | row | 42 | 0.704991 | 0.414352 | 0.497145 | 0.254274 | 0.562500 |
| old_length | 1 | family | 8 | 0.600295 | 0.750000 | 0.816667 | 0.205290 | 0.750000 |
| old_length | 1 | row | 48 | 0.601828 | 0.751736 | 0.805642 | 0.206176 | 0.708333 |
| old_length | 2 | family | 8 | 0.728496 | 0.562500 | 0.667857 | 0.265769 | 0.625000 |
| old_length | 2 | row | 48 | 0.739286 | 0.567708 | 0.641433 | 0.268313 | 0.604167 |
| old_length | 3 | family | 7 | 0.651356 | 0.750000 | 0.638889 | 0.224998 | 0.708333 |
| old_length | 3 | row | 40 | 0.641203 | 0.751918 | 0.574329 | 0.219888 | 0.722506 |
| old_length | 4 | family | 7 | 0.651549 | 0.750000 | 0.755556 | 0.229553 | 0.541667 |
| old_length | 4 | row | 42 | 0.655288 | 0.641204 | 0.629426 | 0.231569 | 0.562500 |
| old_length | 5 | family | 7 | 0.756862 | 0.250000 | 0.383333 | 0.281316 | 0.125000 |
| old_length | 5 | row | 42 | 0.761374 | 0.326389 | 0.336574 | 0.283473 | 0.319444 |
| old_length | 6 | family | 7 | 0.626033 | 0.750000 | 0.755556 | 0.218648 | 0.541667 |
| old_length | 6 | row | 42 | 0.628731 | 0.724537 | 0.610077 | 0.219903 | 0.694444 |
| old_length | 7 | family | 7 | 0.533278 | 0.833333 | 0.916667 | 0.174615 | 0.875000 |
| old_length | 7 | row | 38 | 0.556276 | 0.822222 | 0.880041 | 0.185386 | 0.822222 |
| old_length | 8 | family | 7 | 0.709688 | 0.333333 | 0.559524 | 0.256778 | 0.583333 |
| old_length | 8 | row | 42 | 0.715834 | 0.532407 | 0.604711 | 0.259033 | 0.583333 |
| old_length | 9 | family | 7 | 0.608468 | 0.833333 | 0.887500 | 0.209562 | 0.750000 |
| old_length | 9 | row | 42 | 0.611153 | 0.796296 | 0.864883 | 0.210867 | 0.722222 |
| old_length | 10 | family | 7 | 0.635191 | 0.666667 | 0.816667 | 0.222752 | 0.541667 |
| old_length | 10 | row | 42 | 0.639392 | 0.606481 | 0.649881 | 0.224460 | 0.583333 |
| rich_counts | 1 | family | 8 | 0.654397 | 0.687500 | 0.792857 | 0.234337 | 0.500000 |
| rich_counts | 1 | row | 48 | 0.659752 | 0.652778 | 0.724637 | 0.237065 | 0.520833 |
| rich_counts | 2 | family | 8 | 0.769858 | 0.562500 | 0.667857 | 0.273671 | 0.625000 |
| rich_counts | 2 | row | 48 | 0.787198 | 0.578125 | 0.611496 | 0.277269 | 0.625000 |
| rich_counts | 3 | family | 7 | 0.639941 | 0.750000 | 0.638889 | 0.220229 | 0.708333 |
| rich_counts | 3 | row | 40 | 0.631682 | 0.759591 | 0.586622 | 0.216064 | 0.722506 |
| rich_counts | 4 | family | 7 | 0.640379 | 0.750000 | 0.755556 | 0.224210 | 0.541667 |
| rich_counts | 4 | row | 42 | 0.644605 | 0.655093 | 0.643006 | 0.226513 | 0.541667 |
| rich_counts | 5 | family | 7 | 0.831553 | 0.250000 | 0.383333 | 0.318281 | 0.125000 |
| rich_counts | 5 | row | 42 | 0.843486 | 0.277778 | 0.325680 | 0.321594 | 0.201389 |
| rich_counts | 6 | family | 7 | 0.634454 | 0.666667 | 0.588889 | 0.224840 | 0.541667 |
| rich_counts | 6 | row | 42 | 0.640369 | 0.662037 | 0.518354 | 0.227526 | 0.506944 |
| rich_counts | 7 | family | 7 | 0.519028 | 0.916667 | 0.950000 | 0.168799 | 0.708333 |
| rich_counts | 7 | row | 38 | 0.541401 | 0.833333 | 0.879022 | 0.179331 | 0.711111 |
| rich_counts | 8 | family | 7 | 0.736926 | 0.500000 | 0.608333 | 0.268597 | 0.583333 |
| rich_counts | 8 | row | 42 | 0.743570 | 0.527778 | 0.570207 | 0.271375 | 0.562500 |
| rich_counts | 9 | family | 7 | 0.596552 | 0.916667 | 0.950000 | 0.204038 | 0.750000 |
| rich_counts | 9 | row | 42 | 0.599788 | 0.833333 | 0.898766 | 0.205570 | 0.750000 |
| rich_counts | 10 | family | 7 | 0.615585 | 0.666667 | 0.816667 | 0.215773 | 0.541667 |
| rich_counts | 10 | row | 42 | 0.621898 | 0.678241 | 0.749113 | 0.218090 | 0.569444 |
