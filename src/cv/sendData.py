import serial
import time

port_name = 'COM3'      
baud_rate = 38400 

def send_serial_data(pos1, pos2):
    with serial.Serial(port_name, baud_rate, timeout=1) as ser:
        hex_data = bytes.fromhex(f"40 {pos1:02X} {pos2:02X} 44")
        ser.write(hex_data)


if __name__ == "__main__":
    while True:
        send_serial_data(1, 2)
        time.sleep(0.1)