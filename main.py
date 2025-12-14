import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def f(x):
    """Целевая функция"""
    return 0.87 * np.sin(1.4 * x) * np.exp(-0.89 * x) + 0.78 * x**2 - 2.06

def dichotomy_method(f, a, b, epsilon=1e-3, delta=None, max_iter=100):
    """
    Метод дихотомии для поиска минимума функции на отрезке [a, b]
    
    Параметры:
    f - функция
    a, b - границы отрезка
    epsilon - точность
    delta - параметр метода (по умолчанию epsilon/2)
    max_iter - максимальное количество итераций
    
    Возвращает:
    x_min - найденная точка минимума
    f_min - значение функции в точке минимума
    history - история итераций
    """
    if delta is None:
        delta = epsilon / 3  # Параметр метода
        
    history = []  # Для хранения истории итераций
    iteration = 0
    
    while (b - a) > epsilon and iteration < max_iter:
        iteration += 1
        mid = (a + b) / 2
        x1 = mid - delta / 2
        x2 = mid + delta / 2
        
        f1 = f(x1)
        f2 = f(x2)
        
        # Сохраняем данные итерации
        history.append({
            'iteration': iteration,
            'a': a,
            'b': b,
            'x1': x1,
            'x2': x2,
            'f(x1)': f1,
            'f(x2)': f2,
            'interval_length': b - a
        })
        
        # Сужение интервала
        if f1 >= f2:
            a = x1  # Новый интервал [x1, b]
        else:
            b = x2  # Новый интервал [a, x2]
    
    # Точка минимума (середина последнего интервала)
    x_min = (a + b) / 2
    f_min = f(x_min)
    
    return x_min, f_min, history

def print_iteration_table(history):
    """Вывод таблицы с итерациями"""
    df = pd.DataFrame(history)
    
    # Настройка форматирования для красивого вывода
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    
    # Форматируем числа для лучшей читаемости
    for col in ['a', 'b', 'x1', 'x2', 'f(x1)', 'f(x2)', 'interval_length']:
        df[col] = df[col].apply(lambda x: f"{x:.6f}")
    
    print("Таблица итераций метода дихотомии:")
    print("=" * 100)
    print(df.to_string(index=False))
    print("=" * 100)

def plot_function_and_iterations(f, a, b, history, x_min, f_min):
    """Построение графика функции и итераций"""
    # Создаем сетку для построения функции
    x_vals = np.linspace(a, b, 1000)
    y_vals = f(x_vals)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # График функции
    ax.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x)')
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('f(x)', fontsize=12)
    ax.set_title('Метод дихотомии: поиск минимума функции f(x) = 0.87·sin(1.4x)·e^(-0.89x) + 0.78x² - 2.06', 
                 fontsize=14, pad=20)
    
    # Отмечаем начальный интервал
    ax.axvline(x=a, color='gray', linestyle='--', alpha=0.7, linewidth=1.5, label='Начальный интервал')
    ax.axvline(x=b, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
    
    # Рисуем интервалы и точки для каждой итерации
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(history)))
    
    for i, iter_data in enumerate(history):
        color = colors[i]
        
        # Вертикальные линии для границ интервала (пунктирные)
        ax.axvline(x=iter_data['a'], color=color, linestyle=':', alpha=0.7, linewidth=0.8)
        ax.axvline(x=iter_data['b'], color=color, linestyle=':', alpha=0.7, linewidth=0.8)
        
        # Точки x1 и x2
        ax.plot(iter_data['x1'], iter_data['f(x1)'], 'o', color=color, 
                markersize=7, markeredgecolor='k', markeredgewidth=0.5)
        ax.plot(iter_data['x2'], iter_data['f(x2)'], 's', color=color, 
                markersize=7, markeredgecolor='k', markeredgewidth=0.5)
        
        # Подписи для первых нескольких итераций
        if i < 3:  # Только для первых 3 итераций
            ax.text(iter_data['x1'], iter_data['f(x1)'] + 0.2, f'x₁({i+1})', 
                   fontsize=9, ha='center', color=color)
            ax.text(iter_data['x2'], iter_data['f(x2)'] - 0.3, f'x₂({i+1})', 
                   fontsize=9, ha='center', color=color)
    
    # Отмечаем найденный минимум
    ax.plot(x_min, f_min, 'ko', markersize=10, 
        label=f'Найденный минимум: x={x_min:.4f}, f(x)={f_min:.4f}')
    
    # Добавляем заливку для конечного интервала
    final_a = history[-1]['a']
    final_b = history[-1]['b']
    ax.axvspan(final_a, final_b, alpha=0.2, color='yellow', 
               label=f'Финальный интервал: [{final_a:.4f}, {final_b:.4f}]')
    
    # Добавляем текст с информацией
    info_text = f'Количество итераций: {len(history)}\n'
    info_text += f'Точность: ε = {epsilon}\n'
    info_text += f'Параметр метода: δ = {epsilon/2:.6f}'
    
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    plt.show()

def main():
    """Основная функция"""
    # Входные данные
    a = -3.0
    b = 3.0
    global epsilon
    epsilon = 1e-3
    
    print("Поиск минимума функции методом дихотомии")
    print("=" * 60)
    print(f"Функция: f(x) = 0.87*sin(1.4*x)*exp(-0.89*x) + 0.78*x² - 2.06")
    print(f"Интервал: [{a}, {b}]")
    print(f"Точность: ε = {epsilon}")
    print(f"Параметр δ = {epsilon/2:.6f}")
    print("=" * 60)
    
    # Поиск минимума методом дихотомии
    x_min, f_min, history = dichotomy_method(f, a, b, epsilon)
    
    # Вывод таблицы итераций
    print_iteration_table(history)
    
    # Вывод результатов
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ:")
    print(f"Найденная точка минимума: x* = {x_min:.6f}")
    print(f"Значение функции в минимуме: f(x*) = {f_min:.6f}")
    print(f"Количество итераций: {len(history)}")
    print(f"Длина конечного интервала: {history[-1]['interval_length']:.6f}")
    print("=" * 60)
    
    # Анализ типа экстремума
    print("\nАНАЛИЗ ТИПА ЭКСТРЕМУМА:")
    
    # Проверяем производные в окрестности найденной точки
    h = 1e-4
    derivative = (f(x_min + h) - f(x_min - h)) / (2 * h)
    second_derivative = (f(x_min + h) - 2*f(x_min) + f(x_min - h)) / (h**2)
    
    print(f"Первая производная в x*: f'(x*) ≈ {derivative:.6f}")
    print(f"Вторая производная в x*: f''(x*) ≈ {second_derivative:.6f}")
    
    if abs(derivative) < 1e-3:
        if second_derivative > 0:
            print("Найден локальный минимум (f'(x) ≈ 0, f''(x) > 0)")
        elif second_derivative < 0:
            print("Найден локальный максимум (f'(x) ≈ 0, f''(x) < 0)")
        else:
            print("Требуется дополнительное исследование (f''(x) ≈ 0)")
    else:
        print("Внимание: производная не близка к нулю. Возможно, достигнута только заданная точность.")
    
    # Построение графика
    plot_function_and_iterations(f, a, b, history, x_min, f_min)
    
    # Дополнительный анализ функции на отрезке
    print("\nДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ:")
    print("Значения функции на границах интервала:")
    print(f"f({a}) = {f(a):.6f}")
    print(f"f({b}) = {f(b):.6f}")
    


if __name__ == "__main__":
    main()