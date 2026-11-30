from Src.geo_parser import parse_series_matrix


def main():
    print("=== HAM GEO VERİLERİ TEMİZLENİYOR VE HAZIRLANIYOR ===")
    parse_series_matrix("GSE6891_series_matrix.txt.gz", "GSE6891")
    parse_series_matrix("GSE26713_series_matrix.txt.gz", "GSE26713")
    parse_series_matrix("GSE13159_series_matrix.txt.gz", "GSE13159")
    print("=== TÜM VERİ SETLERİ HAZIR ===")


if __name__ == "__main__":
    main()