import serial

port_name = 'COM3'      
baud_rate = 38400 

def send_serial_data(pos1, pos2):
    # 使用 with 语句安全地打开串口并发送数据
    with serial.Serial(port_name, baud_rate, timeout=1) as ser:
        hex_data = bytes.fromhex(f"40 {pos1:02X} {pos2:02X} 44")
        ser.write(hex_data)


while True:
    pos1 = int(input("Enter pos1: "))
    pos2 = int(input("Enter pos2: "))
    send_serial_data(pos1, pos2)
