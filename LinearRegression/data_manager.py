import algorithm
import time

# 時間を計測
def measure(n : int):
    start = time.perf_counter()
    
    x = algorithm.generate_array(n)
    sorted_x = algorithm.quick_sort(x) # 処理時間を調べたい関数

    print(f"n = {n} ,先頭の要素を表示: {sorted_x[:10]}")
    end = time.perf_counter()

    second = end - start
    return second

# まとめて時間を計測
# 配列nに対して、それぞれの処理時間を返す
def measure_batch(n_list : list[int]):
    times : list[float] = []
    for n in n_list:
        times.append(measure(n))
    return times

        
