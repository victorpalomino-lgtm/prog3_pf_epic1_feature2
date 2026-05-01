#pragma once
#include <vector>
#include <initializer_list>
#include <stdexcept>

namespace utec::tf {

    class Shape {
    public:
        Shape()= default;

        //Constructor con lista de inicializacion
        Shape(std::initializer_list<int> dims): dims_(dims) {
            validate();
        }


        //Constructor con vector aqui moví los datos para que sea mas rapido
        explicit Shape(std::vector<int> dims): dims_(dims) {
            validate();
        }


        //Devuelve el rango del tensor
        [[nodiscard]] size_t rank() const {
            return dims_.size();
        }


        //Calcula el numero total de elementos multiplicando todo
        [[nodiscard]] size_t numel() const {

            if (dims_.empty()) return 0;
            size_t total= 1;
            for (int i = 0; i < dims_.size(); i++) {
                total*= (size_t)dims_[i];
            }
            return total;
        }


        [[nodiscard]] const std::vector<int>& dims() const {
            return dims_;

        }

        //Acceso a una dimension especifica
        int operator[](size_t i) const {
            return dims_.at(i);

        }

        //Para comparar si dos shapes son iguales
        bool operator==(const Shape& other) const= default;


        private:


        std::vector<int> dims_;

        //El pdf dice que las dimensiones deben ser positivas
        void validate() const {
            for (int d: dims_) {
                if (d<= 0) {
                    throw std::invalid_argument("toda dimension debe ser positiva");
                }
            }
        }
    };

}