# funtions = the block of code which is reusable and can be callled 
# place () after the function name to call it

# def greet_user(name):
#     print(f"Hello, {name}! Welcome to the program.")


# greet_user(input("Enter your name: ")) # calling the function




# create a the airthmetic calculator using functions

# def calculator(a,b, operation):
#     if operation == "add" or operation == "+":
#         return a + b
#     elif operation == "subtract" or operation == "-":
#         return a - b
#     elif operation == "multiply" or operation == "*":
#         return a * b
#     elif operation == "divide" or operation == "/":
#         if b != 0:
#             return a / b
#         else:
#             return "Error: Division by zero is not allowed."
#     else:
#         return "Error: Invalid operation. Please choose add, subtract, multiply, or divide."

# print("Welcome to the Arithmetic Calculator!")
# num1 = float(input("Enter the first number: "))
# num2 = float(input("Enter the second number: "))
# operation = input("Enter the operation (add, subtract, multiply, divide): ").lower()

# result = calculator(num1, num2, operation)
# print(f"The result of {operation}ing {num1} and {num2} is: {result}")

# default arguments 
# def net_price(price, tax_rate=0.05):
#     return price + (price * tax_rate)
# print(net_price(100))  # Uses default tax_rate of 0.05
# print(net_price(100, 0.1))  # Overrides default tax_rate with 0.1
# print(net_price(200))  # Uses default tax_rate of 0.05
# print(net_price(200, 0.2))  # Overrides default tax_rate with 0.2

# def net_price(price, discount = 0.1, tax = 0.05):
#     return price - (price * discount) + (price * tax)
# print(net_price(100, 0.1, 0.05))  # Applies discount and tax
# print(net_price(100, 0.2, 0.06))  # Applies different discount and tax

# def net_price(price, discount , tax):
#     return price - (price * discount) + (price * tax)
# x = float(input("enter the price: $"))
# y = float(input("enter the discount: $"))
# z = float(input("enter the tax: $"))
# print(f"the net price is: ${net_price(x,y,z)}")


# import time

# def count(start, end):
#     for i in range(start, end + 1):
#         print(i)
#         time.sleep(1)  # Pause for 1 second between numbers
#     print("end of the count")
    
# count(1, 10)  # Call the function to count from 1 to 10

#keyword arguments = an argument preceded by an identifier
# helps with readability
# order of arguments dosent matter

# def greet_user(title, designation, name, lastname):
#     print(f"{title} {designation} {name} {lastname}")

# greet_user("hello","mr" ,"agrim" , "jain")
# greet_user("hello","agrim" , "jain", "mr")


# arbitrary arguments = these are of two types
##  *args = allows you to pass multiple non-key arguments
## **kwargs = allows you to pass multiple keywords arguments
 #      * unpacking operator

# def add(*args):
#     print(type(args))
#     total = 0
#     for arg in args:
#         total += arg
#     return total
    
# print(add(1, 2, 3))


# kwargs

# def print_address_function(**kwargs):
#     print(type(kwargs))
#     for value in kwargs.values():
#         print(value)
#     for key in kwargs.keys():
#         print(key)
        

# print_address_function (
#     street = "296 a new prempuri",
#     city = "meerut",
#     state = "uttar pradesh",
#     country = "india")

# def shipping_address(*args,**kwargs):
#     for arg in args:
#         print (arg, end = "")
#     print()
#     for value in kwargs.values():
#         print(value, end = "")

    

# shipping_address("mr ", "agrim ", "jain ",
#                  house_no = "296 a ",
#                  street_name = "new prempuri ",
#                  road_name = "railway road ",
#                  city = "meerut ",
#                  state = "U.P. ",
#                  country = "india ",
#                  pincode = "250002 "
#                  )

# iterable = an object / collection that can be returned its element one at a time 
#            allowing it to be iterated over in a loop




# list comprehension :  a consize way to create lists in python
 
# doubles = []
# for x in range (1, 11):
#     doubles.append(x*2)    
# print(doubles)

# doulbles2 = [ expression for value in iterable if condition]

dub = [x*2 for x in range(1, 11)]
print(dub)

triple = [x*3 for x in range(1, 11)]
print(triple)




