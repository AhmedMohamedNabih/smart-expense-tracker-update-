import pandas as pd
import random

selected_features = [
    'avg_spend_ratio',
    'months_over_spending',
    'avg_food_pct_salary',
    'avg_drink_pct_salary',
    'avg_shopping_pct_salary',
    'avg_transport_pct_salary',
    'avg_bills_pct_salary',
    'avg_health_pct_salary',
    'avg_entertainment_pct_salary',
]

baseline_categories = [
    'avg_food_pct_salary',
    'avg_drink_pct_salary',
    'avg_shopping_pct_salary',
    'avg_transport_pct_salary',
    'avg_bills_pct_salary',
    'avg_health_pct_salary',
    'avg_entertainment_pct_salary'
]


def build_features(salary, spend_dict):

    salary = float(salary) if salary else 0.0
    salary_safe = salary if salary > 0 else 0.0

    total_spend = sum(float(v) for v in spend_dict.values())

    avg_spend_ratio = (total_spend / salary_safe) if salary_safe > 0 else 0.0

    months_over_spending = 1 if (salary_safe > 0 and total_spend > salary_safe) else 0

    data = {
        "avg_spend_ratio": avg_spend_ratio,
        "months_over_spending": months_over_spending,

        "avg_food_pct_salary": (spend_dict["food"] / salary_safe) if salary_safe > 0 else 0.0,
        "avg_drink_pct_salary": (spend_dict["drink"] / salary_safe) if salary_safe > 0 else 0.0,
        "avg_shopping_pct_salary": (spend_dict["shopping"] / salary_safe) if salary_safe > 0 else 0.0,
        "avg_transport_pct_salary": (spend_dict["transport"] / salary_safe) if salary_safe > 0 else 0.0,
        "avg_bills_pct_salary": (spend_dict["bills"] / salary_safe) if salary_safe > 0 else 0.0,
        "avg_health_pct_salary": (spend_dict["health"] / salary_safe) if salary_safe > 0 else 0.0,
        "avg_entertainment_pct_salary": (spend_dict["entertainment"] / salary_safe) if salary_safe > 0 else 0.0,
    }

    return pd.DataFrame([data])


def prepare_for_clustering(df):
    return df[selected_features]


def generate_final_recommendation(row, baseline_mean_df, threshold=0.05):

    categories_info = {

        'avg_food_pct_salary': {
            "name": "الأكل",
            "tips": {
                "low": [
                    "مصاريف الأكل أعلى شوية من الطبيعي — حاول تطبخ في البيت أكتر.",
                    "الأكل من برا ممكن يزود مصاريفك — جرب تعتمد على البيت.",
                    "تقليل المطاعم شوية ممكن يوفر جزء كويس من مرتبك."
                ],
                "medium": [
                    "طلبات المطاعم بتأثر على ميزانيتك — حاول تقللها.",
                    "تخطيط الوجبات في البيت ممكن يقلل مصاريف الأكل.",
                    "لو قللت الأكل من برا شوية هتوفر مبلغ محترم."
                ],
                "high": [
                    "مصاريف الأكل عالية جداً — حاول تعتمد على الطبخ في البيت.",
                    "الأكل من برا بيأكل جزء كبير من مرتبك.",
                    "تقليل المطاعم هيكون له تأثير كبير على ميزانيتك."
                ]
            }
        },

        'avg_drink_pct_salary': {
            "name": "المشروبات",
            "tips": {
                "low": [
                    "مصاريف المشروبات أعلى من الطبيعي شوية — حاول تقلل الكافيهات.",
                    "جرب تعمل القهوة في البيت بدل الكافيه.",
                    "تقليل زيارات الكافيه ممكن يوفر معاك فلوس."
                ],
                "medium": [
                    "المشروبات بتاخد نسبة ملحوظة من مرتبك.",
                    "حدد عدد مرات للكافيه في الأسبوع.",
                    "لو عملت مشروباتك في البيت هتوفر مبلغ كويس."
                ],
                "high": [
                    "مصاريف الكافيهات عالية جداً.",
                    "الكافيهات بتستهلك جزء كبير من مرتبك.",
                    "حدد ميزانية شهرية للمشروبات."
                ]
            }
        },

        'avg_shopping_pct_salary': {
            "name": "التسوق",
            "tips": {
                "low": [
                    "مصاريف التسوق أعلى شوية من الطبيعي.",
                    "فكر قبل أي شراء جديد.",
                    "حدد قائمة مشتريات قبل ما تشتري."
                ],
                "medium": [
                    "التسوق بياخد نسبة كبيرة من مرتبك.",
                    "اعمل قائمة بالمشتريات الضرورية.",
                    "تجنب الشراء العشوائي."
                ],
                "high": [
                    "مصاريف التسوق عالية جداً.",
                    "حدد ميزانية ثابتة للتسوق.",
                    "اشترِ الأشياء الضرورية فقط."
                ]
            }
        },

        'avg_transport_pct_salary': {
            "name": "المواصلات",
            "tips": {
                "low": [
                    "مصاريف المواصلات أعلى شوية من الطبيعي.",
                    "جرب تجمع مشاويرك في مرة واحدة.",
                    "خطط تنقلاتك لتقليل التكلفة."
                ],
                "medium": [
                    "المواصلات بتاخد نسبة كبيرة من مرتبك.",
                    "استخدم المواصلات العامة أكتر.",
                    "جرب بدائل أوفر للتنقل."
                ],
                "high": [
                    "مصاريف التنقل عالية جداً.",
                    "راجع مشاويرك وشوف إيه ممكن تقلله.",
                    "فكر في وسائل نقل أوفر."
                ]
            }
        },

        'avg_bills_pct_salary': {
            "name": "الفواتير",
            "tips": {
                "low": [
                    "الفواتير أعلى شوية من الطبيعي.",
                    "راجع استهلاكك للكهرباء والمياه.",
                    "تقليل الاستهلاك البسيط ممكن يوفر مبلغ كويس."
                ],
                "medium": [
                    "الفواتير بتاخد نسبة ملحوظة من مرتبك.",
                    "تابع استهلاك الكهرباء والأجهزة.",
                    "راجع الاشتراكات الشهرية."
                ],
                "high": [
                    "الفواتير عالية جداً.",
                    "راجع كل الاشتراكات الشهرية.",
                    "شوف إيه ممكن تلغيه أو تقلله."
                ]
            }
        },

        'avg_health_pct_salary': {
            "name": "الصحة",
            "tips": {
                "low": [
                    "مصاريف الصحة أعلى شوية من الطبيعي.",
                    "راجع المصاريف الطبية غير الضرورية.",
                    "لو عندك تأمين صحي استخدمه."
                ],
                "medium": [
                    "المصاريف الصحية بتاخد نسبة كبيرة.",
                    "حاول تخطط المصاريف الطبية.",
                    "استفد من التأمين الصحي إن وجد."
                ],
                "high": [
                    "مصاريف الصحة عالية جداً.",
                    "حاول البحث عن بدائل أقل تكلفة.",
                    "خطط للمصاريف الصحية مسبقاً."
                ]
            }
        },

        'avg_entertainment_pct_salary': {
            "name": "الترفيه",
            "tips": {
                "low": [
                    "مصاريف الترفيه أعلى شوية من الطبيعي.",
                    "حدد ميزانية للخروجات.",
                    "جرب أنشطة ترفيهية أقل تكلفة."
                ],
                "medium": [
                    "الترفيه بياخد نسبة ملحوظة من مرتبك.",
                    "قلل عدد الخروجات الشهرية.",
                    "اختار أنشطة أوفر."
                ],
                "high": [
                    "مصاريف الترفيه عالية جداً.",
                    "حدد سقف ثابت للترفيه.",
                    "قلل الخروجات لمرة أو مرتين في الشهر."
                ]
            }
        }
    }

    cluster_id   = row['cluster']
    spend_ratio  = float(row['avg_spend_ratio'])
    ratio_pct    = round(spend_ratio * 100)

    if spend_ratio < 0.5:
        level_msg = f"إنفاقك {ratio_pct}% من مرتبك — وضعك المالي ممتاز، كمّل كده"
    elif spend_ratio < 0.75:
        level_msg = f"إنفاقك {ratio_pct}% من مرتبك — وضعك مستقر وكويس"
    elif spend_ratio < 1.0:
        level_msg = f"إنفاقك {ratio_pct}% من مرتبك — قريب من الحد الأقصى، انتبه "
    else:
        overspend = round((spend_ratio - 1) * 100)
        level_msg = f"إنفاقك {ratio_pct}% من مرتبك — بتصرف أكتر من دخلك بنسبة {overspend}% "

    deviations = []

    for col, info in categories_info.items():
        current  = float(row[col])
        baseline = float(baseline_mean_df.loc[cluster_id, col])

        if baseline == 0:
            continue

        relative_diff = (current - baseline) / baseline

        if relative_diff > threshold:

            percent = round(relative_diff * 100)

            if percent < 30:
                severity = "low"
            elif percent < 60:
                severity = "medium"
            else:
                severity = "high"

            tip = random.choice(info["tips"][severity])

            deviations.append((info["name"], percent, tip))

    if not deviations:
        encouragements = [
            "مصروفاتك متوازنة في كل الفئات، استمر على نفس النهج!",
            "إنت بتتحكم في مصاريفك بشكل ممتاز.",
            "مصاريفك منظمة وفي حدودها الطبيعية."
        ]
        return f"{level_msg}\n\n {random.choice(encouragements)}"

    deviations_sorted = sorted(deviations, key=lambda x: x[1], reverse=True)

    tips_lines = []
    for name, percent, tip in deviations_sorted[:3]:
        tips_lines.append(f"• {tip} (أعلى من الطبيعي بـ {percent}%)")

    tips_text = "\n".join(tips_lines)

    return f"{level_msg}\n\n توصيات:\n{tips_text}"