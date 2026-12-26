# Tuning sweep (6 depths, cold, geometric mean)

## stock: 49 of 65 settings pass at every depth

- `stock@16,1,4` 5483.9 us
- `stock@16,2,4` 5751.1 us
- `stock@16,1,2` 5770.9 us
- `stock@32,1,8` 5970.6 us
- `stock@16,4,4` 6013.8 us
- its own setting: `stock` 8599.5 us

## pr75862: 49 of 65 settings pass at every depth

- `pr75862@16,1,4` 4991.9 us
- `pr75862@16,2,4` 5177.2 us
- `pr75862@16,4,4` 5437.4 us
- `pr75862@32,2,4` 5743.3 us
- `pr75862` 5747.3 us
- its own setting: `pr75862` 5747.3 us

## fi_b12x: 3 of 3 settings pass at every depth

- `fi_b12x@2` 6352.3 us
- `fi_b12x@1` 8278.0 us
- `fi_b12x@4` 9735.4 us

