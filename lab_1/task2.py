import pandas as pd
import matplotlib.pyplot as plt

def _matplitlib():
    df = pd.read_csv('StudentsPerformance.csv')
    print(df.head())

    plt.hist(df['race/ethnicity'], bins=5, edgecolor='black', alpha=1)
    plt.show()

    print(df['math score'].median())
    print(df['math score'].mean())

    plt.boxplot(df['math score'])
    plt.show()

    print(f'\n{df['parental level of education'].describe()}')
    print(f'\n{df['math score'].describe()}')

    print('\nРаспределение пользователей по полу')
    gender_counts = df.groupby('gender').size()
    print(gender_counts)

    grouped = df.groupby('parental level of education')
    average_scores = grouped[['math score', 'reading score', 'writing score']].mean()
    print(average_scores)

    average_math_scores = df.groupby('race/ethnicity')['math score'].mean()
    best_group = average_math_scores.idxmax()
    best_score = average_math_scores.max()

    print(f'\nСреднее по группам:')
    print(average_math_scores)
    print(f'Лучшая группа по среднему значению по математике: {best_group}')
    print(f'Среднее значение: {best_score}')

if __name__ == '__main__':
    _matplitlib()
