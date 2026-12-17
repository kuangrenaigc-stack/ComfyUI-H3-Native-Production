from pathlib import Path

ADAPTER=Path('/opt/h3/support/adapter')


def draft_geometry(width, height):
    if any(type(n) is not int or n < 64 or n % 64 for n in (width, height)):
        raise ValueError('2倍潛空間放大要求最終寬高為64的倍數；一採寬高各為一半，不會自動改尺寸。')
    if not 1080 <= max(width,height) <= 1920:
        raise ValueError('成片長邊須介於1080至1920；以64對齊尺寸為準。')
    if min(width,height)>1280 or width*height>1920*1088:
        raise ValueError('超出現有短邊或總像素安全範圍。')
    return [height//2, width//2]
