#ifndef PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_SHAPE_H
#define PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_SHAPE_H

#include <vector>
#include <initializer_list>
#include <stdexcept>

namespace utec::tf {

    class Shape {
    public:

        Shape()= default;

        //constructor con lista tipo {2, 3, 4}
        Shape(std::initializer_list<int> dims) : dims_(dims) {
            validar();
        }


        //constructor con vector lo muevo para no copiar de mas
        explicit Shape(std::vector<int> dims) : dims_(std::move(dims)) {
            validar();
        }


        //cuantas dimensiones tiene
        [[nodiscard]] size_t rank() const {
            return dims_.size();
        }



        //total de elementos (multiplica todas las dims)
        [[nodiscard]] size_t numel() const {
            if (dims_.empty()) return 0;
            size_t total= 1;

            for (int d : dims_) {
                total*= (size_t)d;
            }

            return total;
        }

        [[nodiscard]] const std::vector<int>& dims() const {
            return dims_;

        }

        //para acceder a una dimension concreta
        int operator[](size_t i) const {
            return dims_.at(i);
        }

        //comparacion
        bool operator==(const Shape& other) const= default;

    private:
        std::vector<int> dims_;

        //todas las dims tienen que ser positivas segun el enunciado
        void validar() const {
            for (int d : dims_) {
                if (d<=0) {
                    throw std::invalid_argument("toda dimension debe ser positiva");
                }
            }
        }
    };

}

#endif //PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_SHAPE_H