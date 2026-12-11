"""Подготовка месячных журналов Cosmetics и расчёт дневных показателей."""

import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter, DayLocator
import numpy as np
import pandas as pd
import seaborn as sns


def read_month(path):
    types = {
        "event_type": "category", "brand": "category", "category_code": "category",
        "user_session": "category", "product_id": "int32", "category_id": "int64",
        "user_id": "int64",
    }
    events = pd.read_csv(path, dtype=types)
    events["event_time"] = pd.to_datetime(
        events["event_time"], format="%Y-%m-%d %H:%M:%S UTC", utc=True
    )
    return events


def missing_summary(events):
    missing = events.isna().sum()
    return pd.DataFrame({"Пропуски": missing, "Доля, %": (100 * missing / len(events)).round(2)})


def price_summary(events):
    price = events["price"]
    groups = np.select(
        [price.isna(), price.lt(0), price.eq(0)],
        ["нет цены", "отрицательная", "ноль"], default="положительная",
    )
    return pd.crosstab(events["event_type"], groups)


def duplicate_example(events, duplicate):
    example = events.loc[duplicate].head(1)
    return events.merge(example, on=list(events.columns)).head(2)


def remove_exact_duplicates(events, duplicate):
    unique = events.loc[~duplicate].copy()
    print(f"Строк до удаления: {len(events):,}. Полных повторов: {duplicate.sum():,}. Осталось: {len(unique):,}.")
    return unique


def cart_intervals(events):
    """Интервал между добавлениями с совпадающими атрибутами, включая пропуски."""
    carts = events.loc[events["event_type"].eq("cart")].sort_values("event_time", kind="stable")
    attributes = ["user_id", "user_session", "product_id", "brand", "category_id", "category_code", "price"]
    previous = carts.groupby(attributes, observed=True, dropna=False, sort=False)["event_time"].shift()
    seconds = (carts["event_time"] - previous).dt.total_seconds()
    return carts, previous, seconds


def repeated_cart_examples(carts, previous, one_second):
    pairs = carts.loc[one_second, ["user_id", "product_id", "price", "event_time"]].head().copy()
    pairs.insert(3, "Предыдущее время", previous.loc[pairs.index])
    return pairs


def daily_repeat_rates(one_second, cart_day):
    rates = one_second.groupby(cart_day).agg(["sum", "count", "mean"])
    rates.columns = ["Пар через 1 с", "Добавлений", "Доля"]
    return rates


REPEAT_THRESHOLD = 0.30


def plot_repeat_rates(rates, mark_crossing=False):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    share = rates["Доля"] * 100
    limit = REPEAT_THRESHOLD * 100
    ax.plot(share.index, share, marker=".", color="#357674")
    ax.axhline(limit, linestyle="--", color="#985425", label=f"Порог очистки · {limit:g}%")
    crossings = share.index[share.gt(limit) & share.shift().le(limit)]
    if mark_crossing and len(crossings):
        day = crossings[0]
        ax.axvline(day, linestyle=":", color="#48536b", label=f"{day:%d.%m} · начало превышения")
    ax.set(title="Повторные добавления в корзину с интервалом в одну секунду",
           xlabel="Дата (UTC)", ylabel="Доля всех добавлений за день, %", ylim=(0, 100))
    ax.xaxis.set_major_locator(DayLocator(bymonthday=[1, 5, 10, 15, 20, 25, 30]))
    ax.xaxis.set_major_formatter(DateFormatter("%d.%m"))
    ax.legend(loc="upper left")
    plt.show()


def remove_repeated_carts(events, one_second, cart_day, rates, threshold=REPEAT_THRESHOLD):
    affected = rates.index[rates["Доля"] > threshold]
    copies = one_second.index[one_second & cart_day.isin(affected)]
    clean = events.drop(index=copies)
    print(f"Дней выше порога: {len(affected)}. Исключено событий корзины: {len(copies):,}.")
    print(f"Осталось после двух проверок: {len(clean):,} событий.")
    return clean


def positive_purchases(events):
    return events.loc[events["event_type"].eq("purchase") & events["price"].gt(0)]


def purchase_example(sales):
    user = sales["user_id"].iloc[0]
    return sales.loc[sales["user_id"].eq(user), ["event_time", "user_session", "product_id", "price"]].head()


def daily_metrics(events, sales):
    """Посетители по всем событиям, покупатели, позиции и выручка по переданным покупкам."""
    visitors = events.groupby(events["event_time"].dt.floor("D"))["user_id"].nunique()
    purchases = sales.groupby(sales["event_time"].dt.floor("D")).agg(
        Покупатели=("user_id", "nunique"), Позиции=("price", "size"), Выручка=("price", "sum")
    )
    return visitors.rename("Посетители").to_frame().join(purchases)


def plot_monthly_revenue(daily):
    peak = daily["Выручка"].idxmax()
    typical = daily["Выручка"].median()
    print(f"Максимум {peak:%d.%m}: {daily.loc[peak, 'Выручка']:,.0f} ден. ед.; медиана дня {typical:,.0f}.")
    print(f"В день максимума было {daily.loc[peak, 'Покупатели']:,} покупателей "
          f"при медиане {daily['Покупатели'].median():,.0f}.")
    ax = sns.lineplot(data=daily, x=daily.index, y="Выручка", color="#357674")
    ax.axhline(typical, linestyle="--", color="#985425", label="Медиана месяца")
    ax.legend()
    ax.set(title=f"Пик выручки месяца пришёлся на {peak:%d.%m}", xlabel="Дата (UTC)", ylabel="Ден. ед.")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


def save_prepared_month(events, csv_path):
    folder = csv_path.parent / "prepared"
    folder.mkdir(exist_ok=True)
    columns = ["event_time", "event_type", "user_id", "brand", "price"]
    events[columns].to_parquet(folder / csv_path.with_suffix(".parquet").name, index=False)
