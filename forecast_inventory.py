"""
FMCG Demand Forecasting & Inventory Optimization MVP
Inputs (CSV expected in the working directory):
- sales_history.csv
- inventory_snapshot.csv
- sku_master.csv
- promotions_calendar.csv
- festive_calendar.csv

Outputs (written next to script):
- forecast.csv
- reorder_plan.csv
- sku_classification.csv
- stockout_analysis.csv

Only uses pandas and numpy.
"""

import argparse
import math
import numpy as np
import pandas as pd

# -----------------------------
# Helper utilities
# -----------------------------

def read_csv_safe(path):
    return pd.read_csv(path)


def first_existing_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column
    return None


def find_date_column(df):
    return first_existing_column(df, ['date', 'week_start_date', 'week_start', 'sale_date', 'transaction_date', 'order_date', 'sales_date'])


def normalize_key_columns(df):
    rename_map = {}
    if 'sku' not in df.columns:
        column = first_existing_column(df, ['sku_id', 'product_id', 'item_id', 'product', 'item'])
        if column:
            rename_map[column] = 'sku'
    if 'outlet_id' not in df.columns:
        column = first_existing_column(df, ['store_id', 'location_id', 'outlet', 'store'])
        if column:
            rename_map[column] = 'outlet_id'
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def ensure_date(df, col, fmt=None):
    # Convert to datetime, infer if needed
    df[col] = pd.to_datetime(df[col], format=fmt, errors='coerce')
    return df


def week_periods(start_date, end_date, freq='W-MON'):
    # returns weekly period start dates (Monday) covering range
    start = pd.to_datetime(start_date).normalize()
    end = pd.to_datetime(end_date).normalize()
    # Align start to previous Monday
    start = start - pd.Timedelta(days=(start.weekday()))
    weeks = pd.date_range(start=start, end=end, freq=freq)
    return weeks

# -----------------------------
# 1) Data loading & preprocessing
# -----------------------------

def load_and_preprocess(input_dir='.'):
    # Read files
    sales = read_csv_safe(f"{input_dir}/sales_history.csv")
    inv = read_csv_safe(f"{input_dir}/inventory_snapshot.csv")
    sku = read_csv_safe(f"{input_dir}/sku_master.csv")
    promo = read_csv_safe(f"{input_dir}/promotions_calendar.csv")
    fest = read_csv_safe(f"{input_dir}/festive_calendar.csv")

    # Ensure date columns (detect common alternatives)
    sales_date_col = find_date_column(sales)
    if sales_date_col and sales_date_col != 'date':
        sales = sales.rename(columns={sales_date_col: 'date'})
    promo_date_col = find_date_column(promo)
    if promo_date_col and promo_date_col != 'date':
        promo = promo.rename(columns={promo_date_col: 'date'})
    fest_date_col = find_date_column(fest)
    if fest_date_col and fest_date_col != 'date':
        fest = fest.rename(columns={fest_date_col: 'date'})

    if 'date' in sales.columns:
        sales = ensure_date(sales, 'date')
    if 'date' in promo.columns:
        promo = ensure_date(promo, 'date')
    if 'date' in fest.columns:
        fest = ensure_date(fest, 'date')
    # Inventory snapshot might have a date-like column
    inv_date_col = first_existing_column(inv, ['snapshot_date', 'snapshot', 'as_of_date', 'date'])
    if inv_date_col and inv_date_col != 'snapshot_date':
        inv = inv.rename(columns={inv_date_col: 'snapshot_date'})
    if 'snapshot_date' in inv.columns:
        inv = ensure_date(inv, 'snapshot_date')

    # Normalize column names to expected defaults if present with other names
    # Expected sales columns: date, outlet_id, sku, qty
    sales.rename(columns=lambda x: x.strip(), inplace=True)

    # If quantity column name differs, try to detect
    if 'qty' not in sales.columns:
        for c in ['quantity', 'sales_qty', 'units_sold']:
            if c in sales.columns:
                sales.rename(columns={c: 'qty'}, inplace=True)
                break

    # Some minimal checks
    if 'qty' not in sales.columns:
        raise ValueError('sales_history.csv must contain a qty column (units sold).')

    # Standardize sku/outlet column names
    for df in [sales, inv, sku, promo, fest]:
        df.rename(columns=lambda x: x.strip(), inplace=True)

    sales = normalize_key_columns(sales)
    inv = normalize_key_columns(inv)
    sku = normalize_key_columns(sku)
    promo = normalize_key_columns(promo)
    fest = normalize_key_columns(fest)

    if 'sku' not in sku.columns:
        raise ValueError('sku_master.csv must contain a sku column or equivalent key.')

    return sales, inv, sku, promo, fest

# -----------------------------
# 2) Build full SKU-outlet-week grid & identify missing rows
# -----------------------------

def build_weekly_grid(sales, sku_df):
    # Add week start (Monday) for grouping
    sales['week_start'] = sales['date'].dt.to_period('W').apply(lambda r: r.start_time)

    # Distinct SKUs and outlets from all available sources
    skus = pd.Index(sales['sku'].dropna().unique())
    if 'sku' in sku_df.columns:
        skus = skus.union(pd.Index(sku_df['sku'].dropna().unique()))

    outlets = pd.Index(sales['outlet_id'].dropna().unique())
    if 'outlet_id' in sku_df.columns:
        outlets = outlets.union(pd.Index(sku_df['outlet_id'].dropna().unique()))

    # Weeks range
    min_date = sales['week_start'].min()
    max_date = sales['week_start'].max()
    weeks = week_periods(min_date, max_date)

    # Cross join
    grid = pd.MultiIndex.from_product([skus, outlets, weeks], names=['sku', 'outlet_id', 'week_start']).to_frame(index=False)

    # Aggregate sales to weekly sku-outlet
    weekly = sales.groupby(['sku', 'outlet_id', 'week_start'], as_index=False).agg({'qty': 'sum'})

    # Merge grid
    df = grid.merge(weekly, on=['sku', 'outlet_id', 'week_start'], how='left')

    # Mark rows that were not present in raw as missing initially (NaN)
    df['data_type'] = np.where(df['qty'].notna(), 'actual', 'missing')
    df['qty'] = df['qty'].astype(float)

    return df

# -----------------------------
# 3) Differentiate TRUE ZERO vs MISSING
# -----------------------------

def label_true_zero(df):
    # For each sku-outlet, check NaN rows: if there exists non-NaN before AND after -> true_zero
    df = df.sort_values(['sku', 'outlet_id', 'week_start']).reset_index(drop=True)

    def detect(group):
        qty = group['qty'].values
        is_na = pd.isna(qty)
        # indices of non-NaN
        non_na_idx = np.where(~is_na)[0]
        res = np.array(['missing'] * len(group), dtype=object)
        res[~is_na] = 'actual'
        if len(non_na_idx) == 0:
            # no sales at all for this sku-outlet: keep missing
            return res
        first, last = non_na_idx[0], non_na_idx[-1]
        # indices between first and last that are NA -> true_zero
        for i in range(first, last + 1):
            if pd.isna(qty[i]):
                res[i] = 'true_zero'
        return res

    df['data_type'] = 'missing'
    for _, group_index in df.groupby(['sku', 'outlet_id']).groups.items():
        group = df.loc[group_index]
        df.loc[group_index, 'data_type'] = detect(group)

    # Fill true_zero qty with 0
    df.loc[df['data_type'] == 'true_zero', 'qty'] = 0

    # Now detect weeks where whole outlet is missing (i.e., all skus missing this outlet-week) and mark as 'missing'
    outlet_week_mask = df.groupby(['outlet_id', 'week_start'])['data_type'].transform(lambda s: (s == 'missing').all())
    df.loc[outlet_week_mask, 'data_type'] = 'missing'

    return df

# -----------------------------
# 4) Forecasting: 6 weeks using last 4-week moving average + uplifts
# -----------------------------

def prepare_calendar_effects(promo_df, fest_df, weeks):
    # Expect promo_df: date, sku, uplift_pct (e.g., 0.2 for +20%)
    # Normalize promotions layout: support promo calendar with start/end and sku lists
    if 'start_date' in promo_df.columns and 'end_date' in promo_df.columns:
        # ensure dates
        promo_df = ensure_date(promo_df, 'start_date')
        promo_df = ensure_date(promo_df, 'end_date')
        # explode sku list if present
        sku_list_col = first_existing_column(promo_df, ['sku_ids', 'sku_list', 'skus', 'sku'])
        rows = []
        for _, r in promo_df.iterrows():
            sku_field = r.get(sku_list_col, None) if sku_list_col else None
            if pd.isna(sku_field):
                skus = [None]
            else:
                if isinstance(sku_field, str):
                    skus = [s.strip() for s in sku_field.split(',')]
                else:
                    skus = [sku_field]
            uplift = r.get('uplift_pct', r.get('uplift', r.get('impact', np.nan)))
            # convert percent to fraction if necessary
            if pd.notna(uplift) and uplift > 1:
                uplift = float(uplift) / 100.0
            for sku in skus:
                # create weekly dates between start and end
                if pd.isna(r['start_date']) or pd.isna(r['end_date']):
                    continue
                wk = pd.date_range(start=r['start_date'], end=r['end_date'], freq='7D')
                for d in wk:
                    rows.append({'sku': sku, 'date': pd.to_datetime(d), 'uplift_pct': uplift})
        promo_df = pd.DataFrame(rows)
    else:
        if 'uplift_pct' not in promo_df.columns:
            for c in ['uplift', 'promotion_uplift']:
                if c in promo_df.columns:
                    promo_df.rename(columns={c: 'uplift_pct'}, inplace=True)
                    break
        # if promo has a direct date column, normalize name
        promo_date_col = find_date_column(promo_df)
        if promo_date_col and promo_date_col != 'date':
            promo_df = promo_df.rename(columns={promo_date_col: 'date'})
    if not promo_df.empty and 'date' in promo_df.columns:
        promo_df['week_start'] = promo_df['date'].dt.to_period('W').apply(lambda r: r.start_time)
        promo_week = promo_df.groupby(['sku', 'week_start'], as_index=False).agg({'uplift_pct': 'max'})
    else:
        promo_week = pd.DataFrame(columns=['sku', 'week_start', 'uplift_pct'])

    # Festive: assign impact pct manually if not provided
    if 'impact_pct' not in fest_df.columns and 'impact' not in fest_df.columns:
        # Create mapping based on event names
        def map_event_impact(name):
            if pd.isna(name):
                return 0.0
            n = str(name).lower()
            if 'diwali' in n:
                return 0.5
            if 'christmas' in n:
                return 0.35
            if 'eid' in n or 'ramadan' in n:
                return 0.3
            if 'new year' in n or 'newyear' in n:
                return 0.25
            # default
            return 0.2
        if 'event_name' in fest_df.columns:
            fest_df['impact_pct'] = fest_df['event_name'].apply(map_event_impact)
        elif 'event' in fest_df.columns:
            fest_df['impact_pct'] = fest_df['event'].apply(map_event_impact)
        else:
            fest_df['impact_pct'] = 0.2
    else:
        if 'impact' in fest_df.columns:
            fest_df.rename(columns={'impact': 'impact_pct'}, inplace=True)

    fest_df['week_start'] = fest_df['date'].dt.to_period('W').apply(lambda r: r.start_time)
    fest_week = fest_df.groupby(['week_start'], as_index=False).agg({'impact_pct': 'max'})

    return promo_week, fest_week


def forecast_6_weeks(df, promo_week, fest_week, sku_master):
    # df: sku-outlet-week with qty and data_type
    # We'll compute historical weekly avg per sku-outlet using last 4 weeks of actual/true_zero data
    df = df.copy()
    df = df.sort_values(['sku', 'outlet_id', 'week_start'])

    # Fill NaN qty with numpy nan kept; only use rows with data_type in ['actual','true_zero'] for history
    hist = df[df['data_type'].isin(['actual', 'true_zero'])].copy()

    # For each sku-outlet, capture last 4 observed weeks before forecast start
    last_week = df['week_start'].max()
    forecast_weeks = [last_week + pd.Timedelta(7 * (i + 1), unit='D') for i in range(6)]
    forecast_weeks = [pd.to_datetime(w).normalize() for w in forecast_weeks]

    # Compute rolling 4-week mean per sku-outlet ending at last_week
    def last_4_mean(group):
        g = group.set_index('week_start').sort_index()
        # pick last 4 weeks <= last_week
        sel = g.loc[g.index <= last_week]
        sel = sel[~sel['qty'].isna()]
        vals = sel['qty'].tail(4).values
        if len(vals) == 0:
            return 0.0
        return float(np.mean(vals))

    if hist.empty:
        base = df[['sku', 'outlet_id']].drop_duplicates().copy()
        base['base_weekly'] = 0.0
    else:
        base = hist.groupby(['sku', 'outlet_id'], as_index=False).apply(lambda g: pd.Series({'base_weekly': last_4_mean(g)})).reset_index(drop=True)
        if 'base_weekly' not in base.columns:
            base = hist.groupby(['sku', 'outlet_id'], as_index=False).agg(base_weekly=('qty', lambda s: float(np.nanmean(s.tail(4))) if len(s.dropna()) else 0.0))

    # Expand base for forecast weeks
    forecast_rows = []
    for _, row in base.iterrows():
        for wk in forecast_weeks:
            forecast_rows.append({'sku': row['sku'], 'outlet_id': row['outlet_id'], 'week_start': wk, 'base_weekly': row['base_weekly']})
    fc = pd.DataFrame(forecast_rows)

    # Merge promo uplift per sku-week
    fc = fc.merge(promo_week, on=['sku', 'week_start'], how='left')
    fc = fc.merge(fest_week, on='week_start', how='left')
    fc['uplift_pct'] = fc['uplift_pct'].fillna(0.0)
    fc['impact_pct'] = fc['impact_pct'].fillna(0.0)

    # Total uplift: multiplicative approx -> (1+promo)*(1+fest)-1
    fc['total_multiplier'] = (1 + fc['uplift_pct']) * (1 + fc['impact_pct'])
    fc['weekly_forecast'] = fc['base_weekly'] * fc['total_multiplier']

    # Apply SKU-level multipliers or caps from sku_master if present
    if 'forecast_factor' in sku_master.columns:
        fc = fc.merge(sku_master[['sku', 'forecast_factor']], on='sku', how='left')
        fc['forecast_factor'] = fc['forecast_factor'].fillna(1.0)
        fc['weekly_forecast'] *= fc['forecast_factor']
    else:
        fc['forecast_factor'] = 1.0

    # Negative guard and round
    fc['weekly_forecast'] = fc['weekly_forecast'].clip(lower=0).round(2)

    # Sum 6-weeks required per sku-outlet
    reorder_needed = fc.groupby(['sku', 'outlet_id'], as_index=False).agg({'weekly_forecast': 'sum'})
    reorder_needed.rename(columns={'weekly_forecast': 'forecast_6_weeks'}, inplace=True)

    # Also export detailed weekly forecast
    fc_out = fc[['sku', 'outlet_id', 'week_start', 'weekly_forecast', 'uplift_pct', 'impact_pct']].copy()

    return reorder_needed, fc_out

# -----------------------------
# 5) SKU Classification
# -----------------------------

def classify_skus(df_weekly, sku_master):
    # df_weekly: original weekly aggregated data
    df_hist = df_weekly[df_weekly['data_type'].isin(['actual', 'true_zero'])].copy()

    # SKU-level weekly avg across outlets
    sku_stats = df_hist.groupby('sku', as_index=False).agg({'qty': ['mean', 'median', 'std', 'max']})
    sku_stats.columns = ['sku', 'avg_weekly', 'median_weekly', 'std_weekly', 'max_weekly']

    if sku_stats.empty:
        sku_out = sku_master.copy()
        if 'sku' not in sku_out.columns:
            sku_out['sku'] = pd.Series(dtype=object)
        sku_out['avg_weekly'] = 0.0
        sku_out['median_weekly'] = 0.0
        sku_out['std_weekly'] = 0.0
        sku_out['max_weekly'] = 0.0
        sku_out['classification'] = 'dead'
        sku_out['seasonal'] = False
        return sku_out

    # Percentile thresholds
    p75 = sku_stats['avg_weekly'].quantile(0.75)
    p25 = sku_stats['avg_weekly'].quantile(0.25)

    def seasonal_flag(row):
        # High coefficient of variation or festival spikes (max >> median)
        if row['avg_weekly'] == 0:
            return False
        cov = row['std_weekly'] / (row['avg_weekly'] + 1e-9)
        if cov > 1.5:
            return True
        if row['median_weekly'] > 0 and row['max_weekly'] / (row['median_weekly'] + 1e-9) > 3:
            return True
        return False

    sku_stats['classification'] = sku_stats.apply(lambda r: 'dead' if r['avg_weekly'] == 0 else ('fast' if r['avg_weekly'] > p75 else ('slow' if r['avg_weekly'] < p25 else 'normal')), axis=1)
    sku_stats['seasonal'] = sku_stats.apply(seasonal_flag, axis=1)

    # Merge additional master info
    sku_out = sku_stats.merge(sku_master, on='sku', how='left')

    return sku_out

# -----------------------------
# 6) Reorder engine
# -----------------------------

def compute_reorder(reorder_needed, inv_snapshot, sku_master):
    # inv_snapshot expected columns: sku, outlet_id, warehouse_qty, in_transit, committed
    inv_snapshot.rename(columns=lambda c: c.strip(), inplace=True)

    # detect relevant inventory columns with common alternatives
    warehouse_col = first_existing_column(inv_snapshot, ['warehouse_qty', 'warehouse_stock', 'warehouse'])
    in_transit_col = first_existing_column(inv_snapshot, ['in_transit', 'in_transit_qty', 'in_transit_quantity'])
    committed_col = first_existing_column(inv_snapshot, ['committed', 'committed_qty', 'committed_quantity'])

    inv_snapshot['warehouse_qty'] = inv_snapshot[warehouse_col] if warehouse_col in inv_snapshot.columns else 0
    inv_snapshot['in_transit'] = inv_snapshot[in_transit_col] if in_transit_col in inv_snapshot.columns else 0
    inv_snapshot['committed'] = inv_snapshot[committed_col] if committed_col in inv_snapshot.columns else 0

    # Choose merge keys depending on whether snapshot is per-outlet or per-sku
    if 'outlet_id' in inv_snapshot.columns:
        merge_keys = ['sku', 'outlet_id']
    else:
        merge_keys = ['sku']

    # Merge
    plan = reorder_needed.merge(inv_snapshot, on=merge_keys, how='left')
    # If merged on sku only, replicate warehouse-level quantities across outlets implicitly present in reorder_needed
    if 'outlet_id' not in plan.columns and 'outlet_id' in reorder_needed.columns:
        plan = plan.merge(reorder_needed[['sku', 'outlet_id']], on='sku', how='left')
    plan[['warehouse_qty', 'in_transit', 'committed']] = plan[['warehouse_qty', 'in_transit', 'committed']].fillna(0)

    plan['available'] = plan['warehouse_qty'] + plan['in_transit'] - plan['committed']
    plan['required'] = plan['forecast_6_weeks']
    plan['raw_reorder'] = (plan['required'] - plan['available']).clip(lower=0)

    # Merge SKU master for MOQ and shelf_life_days
    sku_master_ = sku_master.copy()
    if 'moq' not in sku_master_.columns:
        sku_master_['moq'] = 1
    if 'shelf_life_days' not in sku_master_.columns:
        sku_master_['shelf_life_days'] = 365

    plan = plan.merge(sku_master_[['sku', 'moq', 'shelf_life_days']], on='sku', how='left')
    plan['moq'] = plan['moq'].fillna(1).astype(int)
    plan['shelf_life_days'] = plan['shelf_life_days'].fillna(365).astype(int)

    # Apply shelf-life cap: reorder <= weekly_forecast * shelf_life_days / 7
    plan['weekly_forecast'] = plan['forecast_6_weeks'] / 6.0
    plan['shelf_cap'] = (plan['weekly_forecast'] * (plan['shelf_life_days'] / 7.0)).round(2)
    plan['shelf_cap'] = plan['shelf_cap'].clip(lower=0)

    plan['reorder_after_cap'] = np.minimum(plan['raw_reorder'], plan['shelf_cap'])

    # Apply MOQ rounding up
    def apply_moq(x, moq):
        if x <= 0:
            return 0
        return math.ceil(x / moq) * moq

    plan['reorder'] = plan.apply(lambda r: apply_moq(r['reorder_after_cap'], max(1, int(r['moq']))), axis=1)
    plan['reorder'] = np.minimum(plan['reorder'], np.ceil(plan['shelf_cap'] / plan['moq']).fillna(0) * plan['moq'])

    # Final fields
    plan_out = plan[['sku', 'outlet_id', 'required', 'available', 'raw_reorder', 'reorder', 'moq', 'shelf_life_days', 'shelf_cap']].copy()

    return plan_out

# -----------------------------
# 7) Stockout analysis (Diwali Oct 2023)
# -----------------------------

def stockout_analysis(sales, sku_master, top_n=14):
    # Filter October 2023
    sales['month'] = sales['date'].dt.to_period('M')
    oct2023 = sales[sales['month'] == pd.Period('2023-10')].copy()
    if oct2023.empty:
        # No data - return empty
        return pd.DataFrame(columns=['sku', 'outlet_id', 'oct_qty', 'prev_4w_avg', 'drop_pct'])

    # For each sku-outlet calculate oct_qty and previous 4-week avg before Oct start
    oct_start = pd.to_datetime('2023-10-01')
    prev_window_end = oct_start - pd.Timedelta(days=1)
    prev_window_start = prev_window_end - pd.Timedelta(days=28)

    prev = sales[(sales['date'] >= prev_window_start) & (sales['date'] <= prev_window_end)].copy()

    oct_agg = oct2023.groupby(['sku', 'outlet_id'], as_index=False).agg({'qty': 'sum'})
    prev_agg = prev.groupby(['sku', 'outlet_id'], as_index=False).agg({'qty': 'mean'})
    prev_agg.rename(columns={'qty': 'prev_4w_avg'}, inplace=True)

    sa = oct_agg.merge(prev_agg, on=['sku', 'outlet_id'], how='left')
    sa['prev_4w_avg'] = sa['prev_4w_avg'].fillna(0)
    sa['drop_pct'] = np.where(sa['prev_4w_avg'] > 0, (sa['prev_4w_avg'] - sa['qty']) / (sa['prev_4w_avg'] + 1e-9), 0)

    # Filter significant drops: prev_4w_avg > some threshold and drop_pct > 0.5
    sa = sa[(sa['prev_4w_avg'] > 0) & (sa['drop_pct'] > 0.3)].copy()
    sa['drop_pct'] = sa['drop_pct'].clip(lower=0)

    # Merge SKU master for context
    sa = sa.merge(sku_master, on='sku', how='left')

    sa_sorted = sa.sort_values(['drop_pct', 'prev_4w_avg'], ascending=[False, False]).head(top_n)
    return sa_sorted[['sku', 'outlet_id', 'qty', 'prev_4w_avg', 'drop_pct']].rename(columns={'qty': 'oct_qty'})

# -----------------------------
# 8) Main pipeline
# -----------------------------

def run_pipeline(input_dir='.', output_dir='.'):
    # Load
    sales, inv, sku_master, promo, fest = load_and_preprocess(input_dir)

    # Build grid and weekly aggregation
    weekly_grid = build_weekly_grid(sales, sku_master)

    # Label true_zero vs missing
    weekly_labeled = label_true_zero(weekly_grid)

    # Prepare calendar effects
    weeks = weekly_labeled['week_start'].unique()
    promo_week, fest_week = prepare_calendar_effects(promo, fest, weeks)

    # Forecasting
    reorder_needed, weekly_forecast = forecast_6_weeks(weekly_labeled, promo_week, fest_week, sku_master)

    # SKU classification
    sku_class = classify_skus(weekly_labeled, sku_master)

    # Reorder computation
    reorder_plan = compute_reorder(reorder_needed, inv, sku_master)

    # Stockout analysis
    stockouts = stockout_analysis(sales, sku_master, top_n=14)

    # Exports
    # Weekly forecast detail -> forecast.csv (one row per sku-outlet-week forecast)
    weekly_forecast.to_csv(f"{output_dir}/forecast.csv", index=False)

    # Reorder plan
    reorder_plan.to_csv(f"{output_dir}/reorder_plan.csv", index=False)

    # SKU classification
    sku_class.to_csv(f"{output_dir}/sku_classification.csv", index=False)

    # Stockout analysis
    stockouts.to_csv(f"{output_dir}/stockout_analysis.csv", index=False)

    return {
        'forecast': f"{output_dir}/forecast.csv",
        'reorder_plan': f"{output_dir}/reorder_plan.csv",
        'sku_classification': f"{output_dir}/sku_classification.csv",
        'stockout_analysis': f"{output_dir}/stockout_analysis.csv",
    }

# -----------------------------
# CLI
# -----------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FMCG Demand Forecast & Reorder MVP')
    parser.add_argument('--input_dir', type=str, default='.', help='Directory containing input CSVs')
    parser.add_argument('--output_dir', type=str, default='.', help='Directory to write output CSVs')
    args = parser.parse_args()

    outputs = run_pipeline(input_dir=args.input_dir, output_dir=args.output_dir)
    print('Outputs written:')
    for k, v in outputs.items():
        print(f"- {k}: {v}")
