import numpy as np
import pandas as pd

def _numpy():
    random_array = np.random.randint(0,10,16)
    two_dim_array = random_array.reshape(4, 4)
    print(f'Двумерный массив:\n{two_dim_array}\n')

    array1, array2 = np.split(two_dim_array,2)
    print(f'Массив 1:\n{array1}\n')
    print(f'Массив 2:\n{array2}\n')

    find_result = array1[array1 == find_value]

    count = len(find_result)
    print(f'Количество 6 в первом массиве:\n{count}\n')

def _pandas():
    series = pd.Series(np.random.randint(0, 100, 10))
    print(f"Объект Series:\n{series}\n")
    print("Сумма:", series.sum())
    print("Среднее:", series.mean())
    print("Максимальное значение:", series.max())
    print("Минимальное значение:", series.min())

    data = np.random.randint(0,10,(4,3))
    data_frame = pd.DataFrame(data)

    data_frame.columns = ['Column1', 'Column2', 'Column3']
    print("\nDataFrame:")
    print(data_frame)

    data_frame = data_frame.drop(1)
    print("\nDataFrame после удаления 2-ой строки:")
    print(data_frame)

    data_frame = data_frame.drop(columns = ['Column3'])
    print("\nDataFrame после удаления столбца 'Column3':")
    print(data_frame)

    print("\nРазмер получившегося DataFrame:", data_frame.shape)

if __name__ == '__main__':
    find_value = 6
    _numpy()
    _pandas()
