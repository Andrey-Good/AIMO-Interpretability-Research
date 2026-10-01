# Все GPU попытки: ID и понятный вход

541 completed trajectories, 542 actual starts; 1235 completed epochs. У interrupted legacy причины нет; запись сохранена без переклассификации в OOM/deadline. Restart — новый fit, не bitwise continuation. Все exact memberships, checkpoints и raw logs остаются приватными. Число эпох ниже — план конфигурации попытки; для legacy started это не число завершённых эпох.

| ID | Статус | Модель / вход | hidden | lr | Эпохи config | seed | Seconds |
|---|---|---|---:|---:|---:|---:|---:|
| outer1-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 63.584952199977124 |
| outer1-combo-0_7_8 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; r2, h2, u2 | 8 | 0.001 | 3 | 42 | 25.649942399992142 |
| outer1-combo-7_8 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; h2, u2 | 8 | 0.001 | 3 | 42 | 20.949215200002072 |
| outer1-combo-7_8_9 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; h2, u2, ru | 8 | 0.001 | 3 | 42 | 26.066500000015367 |
| outer1-combo-8_9 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; u2, ru | 8 | 0.001 | 3 | 42 | 20.644893300021067 |
| outer1-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 11.475456399988616 |
| outer1-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 64.60886019997997 |
| outer1-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 63.59925950001343 |
| outer1-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 63.309972799994284 |
| outer1-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 19.93200810000417 |
| outer1-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 20.219436999992467 |
| outer1-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 20.19390199999907 |
| outer1-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 20.000834900012705 |
| outer1-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 19.929162700020242 |
| outer1-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 20.224327900010394 |
| outer1-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 20.303252200013958 |
| outer1-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 20.469578199990792 |
| outer1-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 20.585704199998872 |
| outer1-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 20.01675300000352 |
| outer1-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 20.150089699978707 |
| outer1-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 19.952260999998543 |
| outer1-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 20.25225859999773 |
| outer1-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 20.225799200008623 |
| outer1-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 19.819658899999922 |
| outer1-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 19.798869499994908 |
| outer1-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 19.808228000008967 |
| outer1-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 19.959325100004207 |
| outer1-nested-k3-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 40.56778879999183 |
| outer1-nested-k3-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 41.07863430000725 |
| outer1-nested-k3-h32-lr0.0003-inner3 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 40.734079099987866 |
| outer1-nested-k3-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 2 | 42 | 40.43765500001609 |
| outer1-nested-k3-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 2 | 42 | 40.83029899999383 |
| outer1-nested-k3-h32-lr0.001-inner3 | completed | GRU: learned; d=32 | 32 | 0.001 | 2 | 42 | 40.464412000001175 |
| outer1-nested-k5-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 4 | 42 | 79.12119589999202 |
| outer1-nested-k5-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 4 | 42 | 77.86449720000383 |
| outer1-nested-k5-h32-lr0.0003-inner3 | completed | GRU: learned; d=32 | 32 | 0.0003 | 4 | 42 | 78.08374200001708 |
| outer1-nested-k5-h32-lr0.0003-inner4 | completed | GRU: learned; d=32 | 32 | 0.0003 | 4 | 42 | 77.11376269999892 |
| outer1-nested-k5-h32-lr0.0003-inner5 | completed | GRU: learned; d=32 | 32 | 0.0003 | 4 | 42 | 75.94756190001499 |
| outer1-nested-selected-seed42 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 23.002463799988618 |
| outer1-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 22.7076226999925 |
| outer1-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 44.02370150000206 |
| outer1-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 14.765036299999338 |
| outer1-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 13.609048099984648 |
| outer1-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 13.572009600000456 |
| outer1-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 13.70269519998692 |
| outer1-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 13.47289639999508 |
| outer1-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 14.402319100001478 |
| outer1-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 15.096815600001719 |
| outer1-single_ra-restart1 | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 25.281968600000255 |
| outer1-single_ra | legacy started; причина исчезновения неизвестна | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 7.092866999999387 |
| outer1-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 13.558412300015334 |
| outer1-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 14.18316769998637 |
| outer1-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 13.510078999999678 |
| outer1-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 13.607665699993959 |
| outer1-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 14.128411200013943 |
| outer10-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 61.10836360001122 |
| outer10-combo-1_4_11 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; a2, rm, rh | 8 | 0.001 | 3 | 42 | 23.94850110000698 |
| outer10-combo-1_4_7 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; a2, rm, h2 | 8 | 0.001 | 3 | 42 | 24.122770500020124 |
| outer10-combo-4_8 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; rm, u2 | 8 | 0.001 | 3 | 42 | 19.132478599989554 |
| outer10-combo-8_9 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; u2, ru | 8 | 0.001 | 3 | 42 | 19.134818599995924 |
| outer10-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 10.587399899988668 |
| outer10-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 60.20416920000571 |
| outer10-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 59.774586799991084 |
| outer10-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 59.965313299995614 |
| outer10-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 18.193308900023112 |
| outer10-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 18.838370599987684 |
| outer10-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 18.374291500018444 |
| outer10-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 18.2764676999941 |
| outer10-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 18.23764539998956 |
| outer10-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 18.648040000000037 |
| outer10-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 18.306815500021912 |
| outer10-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 18.834806500002742 |
| outer10-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 18.31695170002058 |
| outer10-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 18.71683779999148 |
| outer10-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 18.336916100000963 |
| outer10-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 18.928465600009076 |
| outer10-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 18.1106751000043 |
| outer10-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 18.10868180001853 |
| outer10-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 18.13710920000449 |
| outer10-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 18.578297400003066 |
| outer10-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 17.89827099998365 |
| outer10-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 19.178658700024243 |
| outer10-nested-k3-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 2 | 42 | 37.988093299994944 |
| outer10-nested-k3-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 2 | 42 | 36.610352999996394 |
| outer10-nested-k3-h16-lr0.001-inner3 | completed | GRU: learned; d=32 | 16 | 0.001 | 2 | 42 | 36.18163770000683 |
| outer10-nested-k3-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 2 | 42 | 37.925750599999446 |
| outer10-nested-k3-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 2 | 42 | 35.954410099977395 |
| outer10-nested-k3-h8-lr0.003-inner3 | completed | GRU: learned; d=32 | 8 | 0.003 | 2 | 42 | 36.44318949998706 |
| outer10-nested-k5-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 4 | 42 | 69.3981397000025 |
| outer10-nested-k5-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 4 | 42 | 70.24411849997705 |
| outer10-nested-k5-h16-lr0.001-inner3 | completed | GRU: learned; d=32 | 16 | 0.001 | 4 | 42 | 71.5294705000124 |
| outer10-nested-k5-h16-lr0.001-inner4 | completed | GRU: learned; d=32 | 16 | 0.001 | 4 | 42 | 69.82978779997211 |
| outer10-nested-k5-h16-lr0.001-inner5 | completed | GRU: learned; d=32 | 16 | 0.001 | 4 | 42 | 69.90225569999893 |
| outer10-nested-selected-seed42 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 23.370214199996553 |
| outer10-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 21.843399100005627 |
| outer10-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 41.4561151000089 |
| outer10-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 11.811703600018518 |
| outer10-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 11.726725500018802 |
| outer10-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 11.73124709998956 |
| outer10-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 11.71765969999251 |
| outer10-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 11.744762200018158 |
| outer10-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 11.703630499978317 |
| outer10-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 12.258724399987841 |
| outer10-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 11.790899299987359 |
| outer10-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 11.795116900000721 |
| outer10-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 11.702803300024243 |
| outer10-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 11.833965900004841 |
| outer10-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 11.698799600009806 |
| outer10-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 11.869024300016463 |
| outer2-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 63.36481999998796 |
| outer2-combo-0_8_9 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; r2, u2, ru | 8 | 0.001 | 3 | 42 | 25.055529100005515 |
| outer2-combo-0_9 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; r2, ru | 8 | 0.001 | 3 | 42 | 20.15881670001545 |
| outer2-combo-7_8_9 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; h2, u2, ru | 8 | 0.001 | 3 | 42 | 25.15386779999244 |
| outer2-combo-8_9 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; u2, ru | 8 | 0.001 | 3 | 42 | 20.070709399995394 |
| outer2-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 10.921498799987603 |
| outer2-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 63.180603299988434 |
| outer2-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 62.002801799972076 |
| outer2-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 61.52362289998564 |
| outer2-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 19.813183799997205 |
| outer2-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 20.17481840000255 |
| outer2-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 20.057268500007922 |
| outer2-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 19.877034999983152 |
| outer2-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 20.079644100012956 |
| outer2-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 20.121369100001175 |
| outer2-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 19.72734969999874 |
| outer2-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 20.571628400008194 |
| outer2-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 20.180243100010557 |
| outer2-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 20.446942799986573 |
| outer2-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 19.89376920001814 |
| outer2-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 19.605850299994927 |
| outer2-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 19.50242109998362 |
| outer2-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 20.635441899998114 |
| outer2-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 20.124675600003684 |
| outer2-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 20.474456299998565 |
| outer2-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 19.783880900009535 |
| outer2-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 19.760181099991314 |
| outer2-nested-k3-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 40.137978599988855 |
| outer2-nested-k3-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 40.014521899982356 |
| outer2-nested-k3-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 39.60573260000092 |
| outer2-nested-k3-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 39.253824399987934 |
| outer2-nested-k3-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 39.25180620001629 |
| outer2-nested-k3-h8-lr0.001-inner3 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 39.48079040000448 |
| outer2-nested-k5-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 76.39530340000056 |
| outer2-nested-k5-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 76.3328746999905 |
| outer2-nested-k5-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 73.26850740000373 |
| outer2-nested-k5-h8-lr0.0003-inner4 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 75.13238019999699 |
| outer2-nested-k5-h8-lr0.0003-inner5 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 76.46986859999015 |
| outer2-nested-selected-seed42 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 42.174414000008255 |
| outer2-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 22.28978009999264 |
| outer2-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 42.938782000012 |
| outer2-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 13.752059999998892 |
| outer2-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 13.122937200008892 |
| outer2-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 13.3525735999865 |
| outer2-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 13.101780199998757 |
| outer2-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 13.013436600012938 |
| outer2-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 13.26290390000213 |
| outer2-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 18.486857500014594 |
| outer2-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 13.180615800025407 |
| outer2-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 13.088865500001702 |
| outer2-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 13.201618499995675 |
| outer2-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 13.209941199980676 |
| outer2-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 13.04263589999755 |
| outer2-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 13.138007800007472 |
| outer3-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 61.35930240000016 |
| outer3-combo-1_3 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; a2, ra | 8 | 0.001 | 3 | 42 | 19.70874509998248 |
| outer3-combo-1_3_5 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; a2, ra, am | 8 | 0.001 | 3 | 42 | 24.70951340001193 |
| outer3-combo-3_4_5 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; ra, rm, am | 8 | 0.001 | 3 | 42 | 25.16891810001107 |
| outer3-combo-3_5 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; ra, am | 8 | 0.001 | 3 | 42 | 19.784561100008432 |
| outer3-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 11.055022100015776 |
| outer3-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 61.7618475999916 |
| outer3-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 61.418142699985765 |
| outer3-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 60.68476410000585 |
| outer3-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 18.38741470000241 |
| outer3-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 18.577154500002507 |
| outer3-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 18.866836300003342 |
| outer3-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 18.983571299992036 |
| outer3-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 18.78883680002764 |
| outer3-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 18.786449300008826 |
| outer3-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 18.369803500012495 |
| outer3-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 18.495006700017257 |
| outer3-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 18.583306400018046 |
| outer3-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 18.516786799998954 |
| outer3-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 18.373658800002886 |
| outer3-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 18.815863099996932 |
| outer3-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 18.572397000010824 |
| outer3-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 18.736405300005572 |
| outer3-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 18.17078919999767 |
| outer3-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 18.578418399993097 |
| outer3-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 18.184802800009493 |
| outer3-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 18.551801699999487 |
| outer3-nested-k3-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 2 | 42 | 39.12765519999084 |
| outer3-nested-k3-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 2 | 42 | 37.279529100022046 |
| outer3-nested-k3-h16-lr0.003-inner3 | completed | GRU: learned; d=32 | 16 | 0.003 | 2 | 42 | 37.51667800001451 |
| outer3-nested-k3-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 39.275156799994875 |
| outer3-nested-k3-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 37.300982400018256 |
| outer3-nested-k3-h8-lr0.001-inner3 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 37.263283100008266 |
| outer3-nested-k5-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 72.05520830000751 |
| outer3-nested-k5-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 71.97406420001062 |
| outer3-nested-k5-h16-lr0.003-inner3 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 72.33821049999096 |
| outer3-nested-k5-h16-lr0.003-inner4 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 73.49031890000333 |
| outer3-nested-k5-h16-lr0.003-inner5 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 72.59791179999593 |
| outer3-nested-selected-seed42 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 22.843251699989196 |
| outer3-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 21.937222100008512 |
| outer3-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 41.716557800013106 |
| outer3-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 12.055477399990195 |
| outer3-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 11.908569499995792 |
| outer3-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 11.930015999998432 |
| outer3-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 11.788787199999206 |
| outer3-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 11.909239500004333 |
| outer3-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 12.02922279998893 |
| outer3-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 11.985508000012487 |
| outer3-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 12.557417900010478 |
| outer3-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 11.905305799999041 |
| outer3-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 11.769345400010934 |
| outer3-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 12.01376000000164 |
| outer3-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 11.870443499996327 |
| outer3-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 11.986721099994611 |
| outer4-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 62.13614139999845 |
| outer4-combo-2_3_12 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; m2, ra, h_minus_r2 | 8 | 0.001 | 3 | 42 | 25.64389979999396 |
| outer4-combo-3_12 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; ra, h_minus_r2 | 8 | 0.001 | 3 | 42 | 20.380312300025253 |
| outer4-combo-3_6 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; ra, a_plus_m2 | 8 | 0.001 | 3 | 42 | 20.528568099980475 |
| outer4-combo-3_6_12 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; ra, a_plus_m2, h_minus_r2 | 8 | 0.001 | 3 | 42 | 25.39003540002159 |
| outer4-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 11.208957800001372 |
| outer4-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 62.81073739999556 |
| outer4-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 62.92236810000031 |
| outer4-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 63.46054259999073 |
| outer4-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 19.480545500002336 |
| outer4-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 20.740108099998906 |
| outer4-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 19.803606600005878 |
| outer4-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 20.163031700009014 |
| outer4-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 19.705983599997126 |
| outer4-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 19.864557200024137 |
| outer4-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 19.751196199998958 |
| outer4-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 20.24381019998691 |
| outer4-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 19.590639200003352 |
| outer4-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 20.406929000018863 |
| outer4-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 19.456876400014153 |
| outer4-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 20.588921499991557 |
| outer4-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 19.52101989998482 |
| outer4-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 19.97131610001088 |
| outer4-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 19.737160899996525 |
| outer4-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 20.085242700006347 |
| outer4-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 19.817153100011637 |
| outer4-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 19.496652100002393 |
| outer4-nested-k3-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 2 | 42 | 40.51484800002072 |
| outer4-nested-k3-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 2 | 42 | 39.81378810000024 |
| outer4-nested-k3-h16-lr0.001-inner3 | completed | GRU: learned; d=32 | 16 | 0.001 | 2 | 42 | 38.944922900001984 |
| outer4-nested-k3-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 2 | 42 | 39.9001856999821 |
| outer4-nested-k3-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 2 | 42 | 39.501115000020945 |
| outer4-nested-k3-h16-lr0.003-inner3 | completed | GRU: learned; d=32 | 16 | 0.003 | 2 | 42 | 39.1710657000076 |
| outer4-nested-k5-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 74.44133090000832 |
| outer4-nested-k5-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 77.22021649999078 |
| outer4-nested-k5-h16-lr0.003-inner3 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 76.03078910001204 |
| outer4-nested-k5-h16-lr0.003-inner4 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 77.79988870001398 |
| outer4-nested-k5-h16-lr0.003-inner5 | completed | GRU: learned; d=32 | 16 | 0.003 | 4 | 42 | 76.30416669999249 |
| outer4-nested-selected-seed42 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 23.117037599993637 |
| outer4-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 22.428977900010068 |
| outer4-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 43.80075269998633 |
| outer4-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 13.201356999983545 |
| outer4-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 13.16594669999904 |
| outer4-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 13.126862999983132 |
| outer4-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 13.126233500021044 |
| outer4-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 13.170244099979755 |
| outer4-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 13.067847400001483 |
| outer4-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 13.076811999984784 |
| outer4-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 13.195260699983919 |
| outer4-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 13.340216000011424 |
| outer4-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 13.156434599979548 |
| outer4-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 13.18340760000865 |
| outer4-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 13.11919699999271 |
| outer4-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 13.645966599986423 |
| outer5-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 57.08061540001654 |
| outer5-combo-0_2_10 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; r2, m2, uh | 8 | 0.001 | 3 | 42 | 23.570229200005997 |
| outer5-combo-2_10 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; m2, uh | 8 | 0.001 | 3 | 42 | 19.06243469999754 |
| outer5-combo-2_7 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; m2, h2 | 8 | 0.001 | 3 | 42 | 18.52586969998083 |
| outer5-combo-2_7_10 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; m2, h2, uh | 8 | 0.001 | 3 | 42 | 24.30483949999325 |
| outer5-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 11.57056960000773 |
| outer5-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 56.946152799995616 |
| outer5-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 59.02127580001252 |
| outer5-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 63.62103680000291 |
| outer5-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 17.550517199997557 |
| outer5-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 18.170716099994024 |
| outer5-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 17.287157200014917 |
| outer5-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 18.115164100017864 |
| outer5-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 17.049830600008136 |
| outer5-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 18.21955139999045 |
| outer5-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 17.798691200005123 |
| outer5-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 17.873307500005467 |
| outer5-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 17.28769630001625 |
| outer5-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 17.97972370000207 |
| outer5-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 17.314027899992652 |
| outer5-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 17.82356509999954 |
| outer5-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 17.769862499990268 |
| outer5-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 18.352267500013113 |
| outer5-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 17.72428460000083 |
| outer5-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 17.90723139999318 |
| outer5-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 17.630031600012444 |
| outer5-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 17.20763070002431 |
| outer5-nested-k3-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 2 | 42 | 35.273305999988224 |
| outer5-nested-k3-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 2 | 42 | 36.261885100015206 |
| outer5-nested-k3-h16-lr0.0003-inner3 | completed | GRU: learned; d=32 | 16 | 0.0003 | 2 | 42 | 35.72005600002012 |
| outer5-nested-k3-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 35.67411250001169 |
| outer5-nested-k3-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 36.387325599993346 |
| outer5-nested-k3-h32-lr0.0003-inner3 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 35.89404250000371 |
| outer5-nested-k5-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 4 | 42 | 68.56666099998984 |
| outer5-nested-k5-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 4 | 42 | 67.28227150000748 |
| outer5-nested-k5-h16-lr0.0003-inner3 | completed | GRU: learned; d=32 | 16 | 0.0003 | 4 | 42 | 68.2621841999935 |
| outer5-nested-k5-h16-lr0.0003-inner4 | completed | GRU: learned; d=32 | 16 | 0.0003 | 4 | 42 | 69.77283659999375 |
| outer5-nested-k5-h16-lr0.0003-inner5 | completed | GRU: learned; d=32 | 16 | 0.0003 | 4 | 42 | 69.82131620001746 |
| outer5-nested-selected-seed42 | completed | GRU: learned; d=32 | 16 | 0.0003 | 2 | 42 | 42.05862190001062 |
| outer5-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 29.52045039998484 |
| outer5-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 49.430536500003655 |
| outer5-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 11.214049599977443 |
| outer5-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 11.140065300016431 |
| outer5-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 11.21226589998696 |
| outer5-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 11.209411200019531 |
| outer5-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 11.343026299990015 |
| outer5-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 11.20702679999522 |
| outer5-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 11.180660299985902 |
| outer5-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 11.68092909999541 |
| outer5-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 11.149864400009392 |
| outer5-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 11.483263400004944 |
| outer5-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 11.082718599995133 |
| outer5-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 11.123253599973395 |
| outer5-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 11.148495800007368 |
| outer6-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 69.29193649999797 |
| outer6-combo-0_11 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; r2, rh | 8 | 0.001 | 3 | 42 | 22.646329100010917 |
| outer6-combo-0_7_11 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; r2, h2, rh | 8 | 0.001 | 3 | 42 | 27.848571700014872 |
| outer6-combo-7_11 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; h2, rh | 8 | 0.001 | 3 | 42 | 22.44468099999358 |
| outer6-combo-7_9_11 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; h2, ru, rh | 8 | 0.001 | 3 | 42 | 27.40068130000145 |
| outer6-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 12.138892199989641 |
| outer6-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 68.33683200000087 |
| outer6-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 68.58175850001862 |
| outer6-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 68.87597179997829 |
| outer6-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 22.276666199992178 |
| outer6-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 21.413189400016563 |
| outer6-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 22.21171519998461 |
| outer6-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 21.81702609997592 |
| outer6-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 21.80305750001571 |
| outer6-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 21.019730300002266 |
| outer6-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 21.835828499984927 |
| outer6-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 22.437031700013904 |
| outer6-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 21.695567899994785 |
| outer6-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 22.1191264000081 |
| outer6-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 22.055609000002733 |
| outer6-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 21.730451599985827 |
| outer6-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 21.5896391000133 |
| outer6-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 22.320877400023164 |
| outer6-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 21.57349389998126 |
| outer6-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 21.409916400007205 |
| outer6-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 21.21155790000921 |
| outer6-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 22.190784600010375 |
| outer6-nested-k3-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 43.504917799989926 |
| outer6-nested-k3-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 44.180208100005984 |
| outer6-nested-k3-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 43.666358499991475 |
| outer6-nested-k3-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 42.913334299984854 |
| outer6-nested-k3-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 44.08949829998892 |
| outer6-nested-k3-h8-lr0.001-inner3 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 43.12240749999182 |
| outer6-nested-k5-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 82.25626719999127 |
| outer6-nested-k5-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 77.67698250000831 |
| outer6-nested-k5-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 80.40095919999294 |
| outer6-nested-k5-h8-lr0.0003-inner4 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 76.79277109997929 |
| outer6-nested-k5-h8-lr0.0003-inner5 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 78.60069469999871 |
| outer6-nested-selected-seed42 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 23.982434200006537 |
| outer6-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 24.695927499997197 |
| outer6-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 47.63785269999062 |
| outer6-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 14.811001399997622 |
| outer6-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 15.208070599997882 |
| outer6-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 15.086144200002309 |
| outer6-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 15.170301500009373 |
| outer6-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 14.874409300013212 |
| outer6-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 15.080172099987976 |
| outer6-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 15.091377500008093 |
| outer6-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 14.932011600001715 |
| outer6-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 14.85129489999963 |
| outer6-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 14.994329000008292 |
| outer6-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 15.066490400000475 |
| outer6-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 14.858178399997996 |
| outer6-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 14.802944499999285 |
| outer7-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 62.73711399998865 |
| outer7-combo-0_7_9 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; r2, h2, ru | 8 | 0.001 | 3 | 42 | 25.48064979998162 |
| outer7-combo-7_8 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; h2, u2 | 8 | 0.001 | 3 | 42 | 20.523265399999218 |
| outer7-combo-7_8_9 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; h2, u2, ru | 8 | 0.001 | 3 | 42 | 25.983984799997415 |
| outer7-combo-7_9 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; h2, ru | 8 | 0.001 | 3 | 42 | 21.400239399983548 |
| outer7-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 11.067398200015305 |
| outer7-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 63.92453530000057 |
| outer7-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 62.93813319999026 |
| outer7-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 62.49463490000926 |
| outer7-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 20.279171900008805 |
| outer7-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 20.674186300020665 |
| outer7-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 21.0475464000192 |
| outer7-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 22.494439100002637 |
| outer7-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 20.32191250001779 |
| outer7-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 20.294093700009398 |
| outer7-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 20.25726980000036 |
| outer7-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 20.737513500003843 |
| outer7-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 20.41233409999404 |
| outer7-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 20.465457700018305 |
| outer7-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 20.345164600003045 |
| outer7-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 20.6021140999801 |
| outer7-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 19.91484529999434 |
| outer7-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 20.534545200003777 |
| outer7-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 20.04096519999439 |
| outer7-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 20.401932899985695 |
| outer7-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 20.606906300003175 |
| outer7-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 20.224103399988962 |
| outer7-nested-k3-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 40.0619458000001 |
| outer7-nested-k3-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 40.50202049998916 |
| outer7-nested-k3-h32-lr0.0003-inner3 | completed | GRU: learned; d=32 | 32 | 0.0003 | 2 | 42 | 41.91513640002813 |
| outer7-nested-k3-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 40.46851860001334 |
| outer7-nested-k3-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 40.39673470001435 |
| outer7-nested-k3-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 41.6902706999972 |
| outer7-nested-k5-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 77.51484439999331 |
| outer7-nested-k5-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 77.15059910001582 |
| outer7-nested-k5-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 75.53399740002351 |
| outer7-nested-k5-h8-lr0.0003-inner4 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 77.57409040001221 |
| outer7-nested-k5-h8-lr0.0003-inner5 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 77.78399399999762 |
| outer7-nested-selected-seed42 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 43.7360606000002 |
| outer7-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 22.403527000016766 |
| outer7-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 43.936209000006784 |
| outer7-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 13.192784899991238 |
| outer7-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 13.0695846999879 |
| outer7-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 13.28944630001206 |
| outer7-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 13.025487800012343 |
| outer7-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 13.073491399991326 |
| outer7-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 13.212133900000481 |
| outer7-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 13.455678700003773 |
| outer7-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 13.275654900004156 |
| outer7-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 13.194160799990641 |
| outer7-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 13.016720999992685 |
| outer7-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 13.207407800015062 |
| outer7-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 13.117113100015558 |
| outer7-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 13.266406400012784 |
| outer8-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 56.058389400015585 |
| outer8-combo-1_12 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; a2, h_minus_r2 | 8 | 0.001 | 3 | 42 | 18.02124709999771 |
| outer8-combo-1_3_5 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; a2, ra, am | 8 | 0.001 | 3 | 42 | 22.39878580000368 |
| outer8-combo-1_6 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; a2, a_plus_m2 | 8 | 0.001 | 3 | 42 | 17.808707399992272 |
| outer8-combo-1_6_12 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; a2, a_plus_m2, h_minus_r2 | 8 | 0.001 | 3 | 42 | 22.828954700002214 |
| outer8-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 10.211380900000222 |
| outer8-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 55.44252850001794 |
| outer8-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 56.27962610000395 |
| outer8-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 56.45609190000687 |
| outer8-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 17.534253799996804 |
| outer8-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 17.21752090001246 |
| outer8-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 17.253885000012815 |
| outer8-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 17.559448899992276 |
| outer8-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 17.371709099999862 |
| outer8-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 17.427608500001952 |
| outer8-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 17.666049499996006 |
| outer8-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 17.46674930001609 |
| outer8-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 17.578144699975383 |
| outer8-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 17.568750100006582 |
| outer8-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 17.698655600019265 |
| outer8-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 17.776895699993474 |
| outer8-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 17.237219699978596 |
| outer8-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 17.645765699999174 |
| outer8-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 17.847989400004735 |
| outer8-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 17.430718999996316 |
| outer8-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 17.485538900014944 |
| outer8-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 17.163638300000457 |
| outer8-nested-k3-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 36.42351709998911 |
| outer8-nested-k3-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 33.9400689000031 |
| outer8-nested-k3-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 35.36451980000129 |
| outer8-nested-k3-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 2 | 42 | 35.45334290000028 |
| outer8-nested-k3-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 2 | 42 | 34.33334569999715 |
| outer8-nested-k3-h8-lr0.003-inner3 | completed | GRU: learned; d=32 | 8 | 0.003 | 2 | 42 | 34.375291500007734 |
| outer8-nested-k5-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 64.87484380000387 |
| outer8-nested-k5-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 64.93915069999639 |
| outer8-nested-k5-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 66.70490280000377 |
| outer8-nested-k5-h8-lr0.0003-inner4 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 64.2107682999922 |
| outer8-nested-k5-h8-lr0.0003-inner5 | completed | GRU: learned; d=32 | 8 | 0.0003 | 4 | 42 | 65.39821769998525 |
| outer8-nested-selected-seed42 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 39.04956959999981 |
| outer8-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 20.70659180000075 |
| outer8-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 37.38199650001479 |
| outer8-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 11.3347797000024 |
| outer8-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 11.332115600001998 |
| outer8-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 11.386627100000624 |
| outer8-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 11.218149499996798 |
| outer8-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 11.397335499990731 |
| outer8-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 11.852352000016253 |
| outer8-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 11.77753940000548 |
| outer8-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 11.220976999989944 |
| outer8-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 11.349984599975869 |
| outer8-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 11.133910000004107 |
| outer8-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 11.213760999991791 |
| outer8-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 11.237131000001682 |
| outer8-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 11.464943400002085 |
| outer9-all_raw468 | completed | GRU: все 468 координат без сжатия | 8 | 0.001 | 3 | 42 | 63.060805700020865 |
| outer9-combo-0_7 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; r2, h2 | 8 | 0.001 | 3 | 42 | 20.832528300001286 |
| outer9-combo-0_7_11 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; r2, h2, rh | 8 | 0.001 | 3 | 42 | 25.963149300019722 |
| outer9-combo-0_7_9 | completed | GRU: финалист screening тройки; validation мог выбрать другую тройку; r2, h2, ru | 8 | 0.001 | 3 | 42 | 27.078289299999597 |
| outer9-combo-0_9 | completed | GRU: финалист screening пары; validation мог выбрать другую пару; r2, ru | 8 | 0.001 | 3 | 42 | 20.793463500012876 |
| outer9-l1max32 | completed | GRU: train L1-отбор, лимит 32; d=32 | 8 | 0.001 | 3 | 42 | 11.206744499999331 |
| outer9-learned16 | completed | GRU: обучаемое линейное сжатие до 16; d=16 | 8 | 0.001 | 3 | 42 | 62.64927049999824 |
| outer9-learned32 | completed | GRU: обучаемое линейное сжатие до 32; d=32 | 8 | 0.001 | 3 | 42 | 62.658644599985564 |
| outer9-learned64 | completed | GRU: обучаемое линейное сжатие до 64; d=64 | 8 | 0.001 | 3 | 42 | 62.70011720000184 |
| outer9-nested-k2-h16-lr0.0003-inner1 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 20.251182899984997 |
| outer9-nested-k2-h16-lr0.0003-inner2 | completed | GRU: learned; d=32 | 16 | 0.0003 | 1 | 42 | 20.412403800000902 |
| outer9-nested-k2-h16-lr0.001-inner1 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 20.019415000017034 |
| outer9-nested-k2-h16-lr0.001-inner2 | completed | GRU: learned; d=32 | 16 | 0.001 | 1 | 42 | 19.499656200001482 |
| outer9-nested-k2-h16-lr0.003-inner1 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 20.453118799981894 |
| outer9-nested-k2-h16-lr0.003-inner2 | completed | GRU: learned; d=32 | 16 | 0.003 | 1 | 42 | 20.03020550002111 |
| outer9-nested-k2-h32-lr0.0003-inner1 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 20.212748899997678 |
| outer9-nested-k2-h32-lr0.0003-inner2 | completed | GRU: learned; d=32 | 32 | 0.0003 | 1 | 42 | 21.89099119999446 |
| outer9-nested-k2-h32-lr0.001-inner1 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 21.226735700009158 |
| outer9-nested-k2-h32-lr0.001-inner2 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 21.111359699978493 |
| outer9-nested-k2-h32-lr0.003-inner1 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 20.16827779999585 |
| outer9-nested-k2-h32-lr0.003-inner2 | completed | GRU: learned; d=32 | 32 | 0.003 | 1 | 42 | 20.334638600004837 |
| outer9-nested-k2-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 19.494691600004444 |
| outer9-nested-k2-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 1 | 42 | 20.47992979999981 |
| outer9-nested-k2-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 19.640143700002227 |
| outer9-nested-k2-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 19.965966999996454 |
| outer9-nested-k2-h8-lr0.003-inner1 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 19.70591729998705 |
| outer9-nested-k2-h8-lr0.003-inner2 | completed | GRU: learned; d=32 | 8 | 0.003 | 1 | 42 | 20.17772890001652 |
| outer9-nested-k3-h8-lr0.0003-inner1 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 40.344215799996164 |
| outer9-nested-k3-h8-lr0.0003-inner2 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 39.78471080001327 |
| outer9-nested-k3-h8-lr0.0003-inner3 | completed | GRU: learned; d=32 | 8 | 0.0003 | 2 | 42 | 39.92574420000892 |
| outer9-nested-k3-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 39.961135899997316 |
| outer9-nested-k3-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 40.06103019998409 |
| outer9-nested-k3-h8-lr0.001-inner3 | completed | GRU: learned; d=32 | 8 | 0.001 | 2 | 42 | 39.296093300014036 |
| outer9-nested-k5-h8-lr0.001-inner1 | completed | GRU: learned; d=32 | 8 | 0.001 | 4 | 42 | 75.0596231999807 |
| outer9-nested-k5-h8-lr0.001-inner2 | completed | GRU: learned; d=32 | 8 | 0.001 | 4 | 42 | 76.22442679997766 |
| outer9-nested-k5-h8-lr0.001-inner3 | completed | GRU: learned; d=32 | 8 | 0.001 | 4 | 42 | 74.40829010002199 |
| outer9-nested-k5-h8-lr0.001-inner4 | completed | GRU: learned; d=32 | 8 | 0.001 | 4 | 42 | 74.55727059999481 |
| outer9-nested-k5-h8-lr0.001-inner5 | completed | GRU: learned; d=32 | 8 | 0.001 | 4 | 42 | 74.82542660000036 |
| outer9-nested-selected-seed42 | completed | GRU: learned; d=32 | 8 | 0.001 | 1 | 42 | 22.922916699986672 |
| outer9-pca32 | completed | GRU: train PCA до 32; d=32 | 8 | 0.001 | 3 | 42 | 22.421101599989925 |
| outer9-pca64 | completed | GRU: train PCA до 64; d=64 | 8 | 0.001 | 3 | 42 | 43.58014179999009 |
| outer9-single_a2 | completed | GRU: энергия attention update; a2 | 8 | 0.001 | 3 | 42 | 13.359443499997724 |
| outer9-single_a_plus_m2 | completed | GRU: энергия суммы двух ветвей; a_plus_m2 | 8 | 0.001 | 3 | 42 | 13.360043199994834 |
| outer9-single_am | completed | GRU: согласованность attention и mlp; am | 8 | 0.001 | 3 | 42 | 13.313468200009083 |
| outer9-single_h2 | completed | GRU: энергия выхода блока; h2 | 8 | 0.001 | 3 | 42 | 13.273511299979873 |
| outer9-single_h_minus_r2 | completed | GRU: энергия фактического обновления блока; h_minus_r2 | 8 | 0.001 | 3 | 42 | 13.231010399991646 |
| outer9-single_m2 | completed | GRU: энергия mlp update; m2 | 8 | 0.001 | 3 | 42 | 13.337669400003506 |
| outer9-single_r2 | completed | GRU: энергия входного residual; r2 | 8 | 0.001 | 3 | 42 | 13.459052999998676 |
| outer9-single_ra | completed | GRU: согласованность residual и attention; ra | 8 | 0.001 | 3 | 42 | 13.277374500001315 |
| outer9-single_rh | completed | GRU: связь входа с выходом; rh | 8 | 0.001 | 3 | 42 | 13.346342099976027 |
| outer9-single_rm | completed | GRU: согласованность residual и mlp; rm | 8 | 0.001 | 3 | 42 | 13.37341520001064 |
| outer9-single_ru | completed | GRU: связь входа с промежуточным состоянием; ru | 8 | 0.001 | 3 | 42 | 13.310586600011447 |
| outer9-single_u2 | completed | GRU: энергия промежуточного residual; u2 | 8 | 0.001 | 3 | 42 | 13.295238199993037 |
| outer9-single_uh | completed | GRU: связь промежуточного состояния с выходом; uh | 8 | 0.001 | 3 | 42 | 13.274225200002547 |
| pilot-learned32-hidden32 | completed | GRU: learned; d=32 | 32 | 0.001 | 1 | 42 | 23.940370600001188 |

Подробная сохранённая история по эпохам — [EPOCHS_RU.md](EPOCHS_RU.md).
