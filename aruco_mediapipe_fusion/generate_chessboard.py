import cv2
import numpy as np
import os
from PIL import Image

def create_chessboard_pattern(width_corners=9, height_corners=6, square_size_mm=25, 
                             page_width_mm=210, page_height_mm=297, 
                             margin_mm=20, dpi=300):
    """
    创建棋盘格图案用于相机校准
    
    参数:
        width_corners: 棋盘格宽度方向上的内角点数
        height_corners: 棋盘格高度方向上的内角点数
        square_size_mm: 每个方格的大小（毫米）
        page_width_mm: 页面宽度（毫米），A4为210mm
        page_height_mm: 页面高度（毫米），A4为297mm
        margin_mm: 页面边距（毫米）
        dpi: 打印分辨率（每英寸点数）
    
    返回:
        保存的图像文件路径
    """
    # 将毫米转换为像素
    mm_to_pixel = dpi / 25.4  # 1英寸 = 25.4毫米
    
    # 计算页面尺寸（像素）
    page_width_px = int(page_width_mm * mm_to_pixel)
    page_height_px = int(page_height_mm * mm_to_pixel)
    
    # 计算边距（像素）
    margin_px = int(margin_mm * mm_to_pixel)
    
    # 计算可用尺寸（减去边距）
    available_width_px = page_width_px - 2 * margin_px
    available_height_px = page_height_px - 2 * margin_px
    
    # 计算棋盘格的方格数（比内角点数多1）
    width_squares = width_corners + 1
    height_squares = height_corners + 1
    
    # 计算每个方格的大小（像素）
    # 以可用空间和需要的方格数来确定
    square_size_px = min(
        available_width_px // width_squares,
        available_height_px // height_squares
    )
    
    # 重新计算实际棋盘格尺寸
    board_width_px = square_size_px * width_squares
    board_height_px = square_size_px * height_squares
    
    # 创建白色背景
    chessboard = np.ones((page_height_px, page_width_px), dtype=np.uint8) * 255
    
    # 计算棋盘格在页面上的起始位置（居中）
    start_x = (page_width_px - board_width_px) // 2
    start_y = (page_height_px - board_height_px) // 2
    
    # 绘制棋盘格
    for i in range(height_squares):
        for j in range(width_squares):
            if (i % 2 == 0 and j % 2 == 0) or (i % 2 == 1 and j % 2 == 1):
                continue  # 保持白色
            
            # 绘制黑色方块
            x1 = start_x + j * square_size_px
            y1 = start_y + i * square_size_px
            x2 = x1 + square_size_px
            y2 = y1 + square_size_px
            
            chessboard[y1:y2, x1:x2] = 0  # 黑色
    
    # 添加信息标题
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = f"Calibration Chessboard: {width_corners}x{height_corners} internal corners"
    text_size = cv2.getTextSize(text, font, 1, 2)[0]
    text_x = (page_width_px - text_size[0]) // 2
    text_y = start_y - 20
    cv2.putText(chessboard, text, (text_x, text_y), font, 1, 0, 2)
    
    # 计算实际方格大小（毫米）
    actual_square_size_mm = square_size_px / mm_to_pixel
    info_text = f"Square size: {actual_square_size_mm:.2f}mm"
    info_size = cv2.getTextSize(info_text, font, 0.7, 1)[0]
    info_x = (page_width_px - info_size[0]) // 2
    info_y = start_y - 50
    cv2.putText(chessboard, info_text, (info_x, info_y), font, 0.7, 0, 1)
    
    # 保存图像
    output_dir = "calibration_pattern"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"chessboard_{width_corners}x{height_corners}.png")
    cv2.imwrite(output_path, chessboard)
    
    # 另外保存一个PDF版本以便直接打印
    pdf_output_path = os.path.join(output_dir, f"chessboard_{width_corners}x{height_corners}.pdf")
    img = Image.fromarray(chessboard)
    img.save(pdf_output_path, "PDF", resolution=dpi)
    
    print(f"棋盘格图案已保存为 {output_path}")
    print(f"PDF版本已保存为 {pdf_output_path}")
    print(f"棋盘格信息:")
    print(f"- 内角点数: {width_corners}x{height_corners}")
    print(f"- 每个方格大小: {actual_square_size_mm:.2f}mm")
    print(f"- 总尺寸: {board_width_px/mm_to_pixel:.2f}mm x {board_height_px/mm_to_pixel:.2f}mm")
    print(f"- 分辨率: {dpi} DPI")
    print("\n请注意记录方格的实际尺寸，在校准时需要输入（毫米转换为米，例如25mm = 0.025m）")
    
    return output_path, pdf_output_path

if __name__ == "__main__":
    # 设置棋盘格参数
    width_corners = 9
    height_corners = 6
    square_size_mm = 25  # 这是初始估计值，实际大小将根据纸张尺寸自动调整
    
    # 生成棋盘格
    create_chessboard_pattern(
        width_corners=width_corners,
        height_corners=height_corners,
        square_size_mm=square_size_mm
    )