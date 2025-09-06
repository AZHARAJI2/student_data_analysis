import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# تعيين البذرة للحصول على نتائج ثابتة
np.random.seed(42)

print("=" * 60)
print("      مشروع تحليل بيانات الطلاب - تطبيق عملي")
print("    Regression | Association Rules | Similarity")
print("=" * 60)

# ============================================================================
# 1. إنشاء البيانات
# ============================================================================

print("\n📊 إنشاء بيانات الطلاب...")

# جدول الطلاب
students_data = {
    'student_id': range(1, 51),  # 50 طالب
    'age': np.random.randint(15, 19, 50),
    'study_hours': np.random.randint(1, 10, 50),
}

# إنشاء درجة الرياضيات مع علاقة منطقية (كلما زادت ساعات الدراسة كلما زادت الدرجة)
students_data['grade'] = (students_data['study_hours'] * 8 +
                          students_data['age'] * 2 +
                          np.random.normal(0, 10, 50)).astype(int)
students_data['grade'] = np.clip(students_data['grade'], 50, 100)  # درجات بين 50-100

students_df = pd.DataFrame(students_data)

# جدول الأنشطة
activities_list = ['Football', 'Music', 'Chess', 'Art', 'Drama', 'Basketball', 'Reading', 'Swimming']
activities_data = []

for student_id in range(1, 51):
    # كل طالب يشترك في 2-4 أنشطة عشوائياً
    num_activities = np.random.randint(2, 5)
    student_activities = np.random.choice(activities_list, num_activities, replace=False)
    activities_data.append({
        'student_id': student_id,
        'activities': list(student_activities)
    })

activities_df = pd.DataFrame(activities_data)

# جدول الدرجات
subjects = ['Math', 'Science', 'English']
grades_data = []

for student_id in range(1, 51):
    base_ability = np.random.normal(75, 15)  # قدرة أساسية للطالب
    for subject in subjects:
        # إضافة تنويع طبيعي للدرجات
        score = base_ability + np.random.normal(0, 8)
        score = np.clip(score, 50, 100)  # درجات بين 50-100
        grades_data.append({
            'student_id': student_id,
            'subject': subject,
            'score': int(score)
        })

grades_df = pd.DataFrame(grades_data)

# عرض البيانات
print(f"\n✅ تم إنشاء البيانات بنجاح:")
print(f"   • عدد الطلاب: {len(students_df)}")
print(f"   • الأنشطة المتاحة: {len(activities_list)}")
print(f"   • المواد الدراسية: {len(subjects)}")

print("\n📋 عينة من بيانات الطلاب:")
print(students_df.head())

print("\n🎯 عينة من بيانات الأنشطة:")
print(activities_df.head())

print("\n📚 عينة من بيانات الدرجات:")
print(grades_df.head())

# ============================================================================
# 2. تطبيق Regression
# ============================================================================

print("\n" + "=" * 60)
print("🔍 الجزء الأول: تطبيق Linear Regression")
print("=" * 60)

# تحضير البيانات للـ Regression
X = students_df[['age', 'study_hours']]
y = students_df['grade']

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# تدريب النموذج
model = LinearRegression()
model.fit(X_train, y_train)

# التنبؤ
y_pred = model.predict(X_test)

# حساب المقاييس
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n📈 نتائج نموذج التنبؤ بدرجة الرياضيات:")
print(f"   • Mean Squared Error: {mse:.2f}")
print(f"   • R² Score: {r2:.3f}")
print(f"   • دقة النموذج: {r2 * 100:.1f}%")

print(f"\n🧮 معاملات النموذج:")
print(f"   • تأثير العمر: {model.coef_[0]:.2f}")
print(f"   • تأثير ساعات الدراسة: {model.coef_[1]:.2f}")
print(f"   • المقطع: {model.intercept_:.2f}")

# مثال على التنبؤ
print(f"\n🎯 مثال على التنبؤ:")
example_student = [[17, 6]]  # طالب عمره 17 سنة ويدرس 6 ساعات
predicted_grade = model.predict(example_student)[0]
print(f"   طالب عمره 17 سنة ويدرس 6 ساعات يومياً")
print(f"   الدرجة المتوقعة في الرياضيات: {predicted_grade:.1f}")

# ============================================================================
# 3. تطبيق Association Rules
# ============================================================================

print("\n" + "=" * 60)
print("🔗 الجزء الثاني: استخراج قواعد الارتباط")
print("=" * 60)

# تحضير البيانات لـ Association Rules
transactions = activities_df['activities'].tolist()

# تحويل البيانات باستخدام TransactionEncoder
te = TransactionEncoder()
te_data = te.fit(transactions).transform(transactions)
activities_encoded_df = pd.DataFrame(te_data, columns=te.columns_)

print(f"\n🔄 تحويل بيانات الأنشطة:")
print(f"   • عدد المعاملات: {len(transactions)}")
print(f"   • عدد الأنشطة الفريدة: {len(te.columns_)}")

# استخراج الأنماط المتكررة
frequent_itemsets = apriori(activities_encoded_df, min_support=0.1, use_colnames=True)
frequent_itemsets = frequent_itemsets.sort_values('support', ascending=False)

print(f"\n📊 الأنماط المتكررة (أكثر 10):")
print(frequent_itemsets.head(10))

# استخراج قواعد الارتباط
if len(frequent_itemsets) > 0:
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.3)
    rules = rules.sort_values(['confidence', 'lift'], ascending=[False, False])

    print(f"\n🎯 أهم قواعد الارتباط:")
    print(f"   • عدد القواعد المستخرجة: {len(rules)}")

    if len(rules) > 0:
        print(f"\n📋 أفضل 5 قواعد ارتباط:")
        for i, row in rules.head(5).iterrows():
            antecedents = list(row['antecedents'])[0] if len(row['antecedents']) == 1 else str(row['antecedents'])
            consequents = list(row['consequents'])[0] if len(row['consequents']) == 1 else str(row['consequents'])
            print(f"   {i + 1}. إذا اشترك في {antecedents} → فسيشترك في {consequents}")
            print(f"      الثقة: {row['confidence']:.3f}, الرفع: {row['lift']:.3f}")
    else:
        print("   ⚠️ لا توجد قواعد ارتباط قوية بالحد الأدنى المطلوب")
else:
    print("   ⚠️ لا توجد أنماط متكررة كافية لاستخراج القواعد")

# ============================================================================
# 4. تطبيق Similarity
# ============================================================================

print("\n" + "=" * 60)
print("📐 الجزء الثالث: حساب التشابه بين الطلاب")
print("=" * 60)

# إعداد مصفوفة الدرجات
grades_pivot = grades_df.pivot(index='student_id', columns='subject', values='score')
print(f"\n📊 مصفوفة درجات الطلاب:")
print(grades_pivot.head())

# حساب التشابه باستخدام Cosine Similarity
similarity_matrix = cosine_similarity(grades_pivot)
similarity_df = pd.DataFrame(similarity_matrix,
                             index=grades_pivot.index,
                             columns=grades_pivot.index)

print(f"\n🧮 مصفوفة التشابه (عينة):")
print(similarity_df.iloc[:5, :5])

# العثور على أكثر الطلاب تشابهاً
print(f"\n🎯 أكثر 10 أزواج من الطلاب تشابهاً:")

# إنشاء قائمة بدرجات التشابه
similarity_pairs = []
for i in range(len(similarity_df)):
    for j in range(i + 1, len(similarity_df)):
        student1 = similarity_df.index[i]
        student2 = similarity_df.index[j]
        similarity_score = similarity_df.iloc[i, j]
        similarity_pairs.append((student1, student2, similarity_score))

# ترتيب الأزواج حسب درجة التشابه
similarity_pairs.sort(key=lambda x: x[2], reverse=True)

# عرض أفضل 10 أزواج
for i, (student1, student2, score) in enumerate(similarity_pairs[:10], 1):
    print(f"   {i}. الطالب {student1} و الطالب {student2}: {score:.3f}")

    # عرض درجات الطالبين
    grades1 = grades_pivot.loc[student1]
    grades2 = grades_pivot.loc[student2]
    print(
        f"      الطالب {student1}: Math={grades1['Math']}, Science={grades1['Science']}, English={grades1['English']}")
    print(
        f"      الطالب {student2}: Math={grades2['Math']}, Science={grades2['Science']}, English={grades2['English']}")
    print()

# ============================================================================
# 5. الخلاصة والتصورات
# ============================================================================

print("\n" + "=" * 60)
print("📋 ملخص النتائج")
print("=" * 60)

print(f"""
🎓 تحليل بيانات {len(students_df)} طالب:

📈 Regression Analysis:
   • دقة التنبؤ بدرجة الرياضيات: {r2 * 100:.1f}%
   • أهمية ساعات الدراسة: {abs(model.coef_[1]):.2f}
   • أهمية العمر: {abs(model.coef_[0]):.2f}

🔗 Association Rules:
   • عدد الأنشطة المختلفة: {len(activities_list)}
   • عدد الأنماط المتكررة: {len(frequent_itemsets)}
   • عدد قواعد الارتباط: {len(rules) if 'rules' in locals() and len(rules) > 0 else 0}

📐 Similarity Analysis:
   • أعلى درجة تشابه: {similarity_pairs[0][2]:.3f}
   • أقل درجة تشابه: {similarity_pairs[-1][2]:.3f}
   • متوسط التشابه: {np.mean([pair[2] for pair in similarity_pairs]):.3f}
""")



# رسم بياني بسيط للنتائج
plt.figure(figsize=(15, 5))

# الرسم الأول: العلاقة بين ساعات الدراسة والدرجات
plt.subplot(1, 3, 1)
plt.scatter(students_df['study_hours'], students_df['grade'], alpha=0.6, color='blue')
plt.xlabel('ساعات الدراسة')
plt.ylabel('درجة الرياضيات')
plt.title('العلاقة بين ساعات الدراسة والدرجات')
plt.grid(True, alpha=0.3)

# الرسم الثاني: توزيع الأنشطة
plt.subplot(1, 3, 2)
activity_counts = {}
for activities in activities_df['activities']:
    for activity in activities:
        activity_counts[activity] = activity_counts.get(activity, 0) + 1

activities_names = list(activity_counts.keys())
activities_counts = list(activity_counts.values())
plt.bar(activities_names, activities_counts, color='green', alpha=0.7)
plt.xlabel('الأنشطة')
plt.ylabel('عدد الطلاب')
plt.title('توزيع الطلاب على الأنشطة')
plt.xticks(rotation=45)

# الرسم الثالث: توزيع درجات التشابه
plt.subplot(1, 3, 3)
similarity_scores = [pair[2] for pair in similarity_pairs]
plt.hist(similarity_scores, bins=20, color='red', alpha=0.7, edgecolor='black')
plt.xlabel('درجة التشابه')
plt.ylabel('عدد الأزواج')
plt.title('توزيع درجات التشابه بين الطلاب')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

