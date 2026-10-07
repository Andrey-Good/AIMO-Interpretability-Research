# Финальный фиксированный план и остановка

Полномочия завершились на первом полезном USER checkpoint. Только2 из8 новых fits/1 из6 сравнений выполнены. Последующие строки остаются неизполненным планом, не разрешением продолжения.

| Порядок | Control | Candidate | Тип | Состояние |
|---:|---|---|---|---|
| 1 | phase_all_p32 | phase_individual_p32 | fragmentation_same_projection | Завершено, USER STOP |
| 2 | sparse_all_p32 | sparse_k1_p32 | fragmentation_same_projection | Не запускалось |
| 3 | sparse_all_p32 | sparse_k2_p32 | fragmentation_same_projection | Не запускалось |
| 4 | sparse_all_p32 | sparse_k4_p32 | fragmentation_same_projection | Не запускалось |
| 5 | phase_all_p32 | phase_pair01_remainder_p32 | fragmentation_same_projection | Не запускалось |
| 6 | phase_individual_p32 | phase_individual_p64 | compression_only_same_individual_views | Не запускалось |

Уникальные8 endpoint фиксировались до качества; другие9 кандидатов исключены по ресурсам до качества. Исторические control/probs/scalers не переиспользовались. В пределах серии один exact текущий control мог бы использоваться повторно.
Сравнение6 — P64 versus P32 на одинаковых individual phase views, отдельный compression-контраст; не pure fragmentation против ALL P32. УвеличениеP не увеличивает независимыйN.
Критерий первой полезной завершённой пары: ≥2 дополнительных верных семейства и LL не хуже, затем STOP и решение пользователя до следующего сравнения. Incomplete pair не интерпретируется.
Настройки, единицы анализа, адаптивный scheduler и ограничения описаны в REPORT_RU.md/result.json. Max48/patience8 не сокращались ради ресурсов. Перед каждым fit admission резервировал current+unfinished pair, validation49pass, setup, checkpoint/bootstrap/completion tail; ресурсный прогноз не гарантировал завершение.
Новый budget17h total61200s включал final reserve3600s; anchor1791376709.087612, science cutoff1791434309.087612, final end1791437909.087612. Не продлевался и не reanchor. Старый12h budget сохранён.
Первый timing launch остановлен до epochs из-за bootstrap/worker ownership; отдельный технический recovery с native Job/lineage CPU проверкой и новым свежим review выполнил3×2 timingepochs в исходном pilot deadline. Timing не давал quality/outer/raw18 conclusions.
Новый запуск требует явного решения пользователя, нового подходящего точного gate/owned namespace и свежей проверки до fit. Этот итог их не создаёт. Исходный manifest-bound ранний PLAN сохранён отдельно без перезаписи.
