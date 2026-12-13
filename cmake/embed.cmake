# Writes a file into a C++ source as a byte array, for a page the server embeds:
#   cmake -DIN=<file> -DOUT=<file.cpp> -DNAME=<symbol> -P embed.cmake
# defines `const unsigned char NAME[]` (with a trailing 0) and `const size_t NAME_size`.

file(READ "${IN}" hex HEX)
string(LENGTH "${hex}" n)
math(EXPR size "${n} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){16})" "\\1\n" bytes "${bytes}")
file(WRITE "${OUT}.tmp"
    "// Generated from ${IN} by cmake/embed.cmake.\n"
    "#include <cstddef>\n"
    "extern const unsigned char ${NAME}[] = {\n${bytes}0x00};\n"
    "extern const std::size_t ${NAME}_size = ${size};\n")
file(COPY_FILE "${OUT}.tmp" "${OUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUT}.tmp")
