# Changelog

## 0.1.1 (2026-12-07)

* Fixed: numbers written with a percent sign (`"64.10%"`) are now read as numbers stored as text, so a column that
  mixes `47.2` and `64.10%` is treated as numeric instead of free text. Found on Nepal's 2011 district census table.

## 0.1.0 (2026-12-02)

First release.

* `scan()`: real and hidden missing values per column, where they are, how hidden codes distort the mean,
  whether missingness depends on other columns or predicts the target, columns missing together and
  mostly-empty rows.
* A recommended fix for every column with its reason, including median by group and `_was_missing` flags.
* `report.fix()` with overrides and a change log; `Fixer` reuses training fill values on new data.
* `reveal()`, `find_hidden()`, `report.plot()`, the `df.nacheck` accessor and `make_messy()`.
