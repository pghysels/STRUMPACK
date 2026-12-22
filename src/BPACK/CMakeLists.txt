target_sources(strumpack
  PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/BPACKOptions.hpp
  ${CMAKE_CURRENT_LIST_DIR}/BPACKOptions.cpp)

install(FILES
  BPACKOptions.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/BPACK)

# where these headers used to live, forwarding to the new names
install(FILES
  compat/HODLROptions.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/HODLR)


if(STRUMPACK_USE_BPACK)
  target_sources(strumpack
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/BPACKMatrix.hpp
    ${CMAKE_CURRENT_LIST_DIR}/BPACKMatrix.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ButterflyMatrix.hpp
    ${CMAKE_CURRENT_LIST_DIR}/ButterflyMatrix.cpp
    ${CMAKE_CURRENT_LIST_DIR}/BPACKWrapper.hpp
    ${CMAKE_CURRENT_LIST_DIR}/BPACKWrapper.cpp)

  install(FILES
    BPACKMatrix.hpp
    ButterflyMatrix.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/BPACK)

  install(FILES
    compat/HODLRMatrix.hpp
    compat/ButterflyMatrix.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/HODLR)
endif()
